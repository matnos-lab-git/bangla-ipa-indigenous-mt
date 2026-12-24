"""Preflight: check that every run of an experiment plan works on THIS machine's GPU, before the
long runs start. About 10-20 minutes (plus model downloads the first time).

  Windows:  .venv\\Scripts\\python.exe src\\preflight.py experiments\\week3_home.json
  Linux:    .venv/bin/python src/preflight.py experiments/week3_lab.json

For each run it uses the run's REAL model and settings, and:
  1. downloads the model (cached for the real run),
  2. trains 15 steps on the LONGEST examples (worst-case GPU memory), then simulates a power cut,
  3. restarts, checks that training RESUMES, and trains to step 30 on ordinary batches (this part
     gives the typical speed, and an estimate of the run's hours),
  4. scores 64 test items with the real beam search,
  5. for NLLB: checks that every training text survives NLLB's tokenizer unchanged,
  6. deletes its temporary files (checkpoints of large models are big).
It prints PASS / FAIL per run with peak GPU memory and speed, and what to change if a run does not
fit. Nothing of the real runs is touched. Safe to stop and re-run at any time.
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
import envsetup  # noqa: F401  (child processes inherit the setting)
from safeio import atomic_write_text

OOM = re.compile(r"(OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED)")


def to_flags(d):
    flags = []
    for k, v in d.items():
        if isinstance(v, bool):
            if v:
                flags.append(f"--{k}")
        else:
            flags += [f"--{k}", str(v)]
    return flags


def run(cmd, log):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    out = r.stdout + "\n" + r.stderr
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n{out}\n")
    return r.returncode, out, time.time() - t


def tail(out, n=6):
    lines = [l for l in out.strip().splitlines() if l.strip()]
    return "\n      ".join(lines[-n:])


TEST_MODE = os.environ.get("IPA_MT_PREFLIGHT_TEST") == "1"   # for testing this script without a GPU


def check_env():
    import torch
    if TEST_MODE:
        return {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": "test",
                "gpu": "TEST-CPU", "vram_gb": 8.0, "bf16": False,
                "free_disk_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1)}
    info = {"python": sys.version.split()[0], "torch": torch.__version__}
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        sys.exit("transformers is not installed: run  pip install -r requirements.txt")
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available. PyTorch was installed without GPU support, or the NVIDIA driver is "
                 "missing/too old. See the README, setup step 2.")
    p = torch.cuda.get_device_properties(0)
    info.update(gpu=p.name, vram_gb=round(p.total_memory / 2**30, 1), bf16=torch.cuda.is_bf16_supported())
    info["free_disk_gb"] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    return info


def check_data(plan):
    data = ROOT / plan["defaults"].get("data", "data/splits")
    sums = data / "SHA256SUMS"
    for f in ("train.jsonl", "dev.jsonl", "test.jsonl"):
        if not (data / f).exists():
            sys.exit(f"Missing {data / f}. Copy the data folder again.")
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            h, name = line.split()
            if hashlib.sha256((data / name).read_bytes()).hexdigest() != h:
                sys.exit(f"{data / name} differs from the original (checksum mismatch). Copy the data folder again.")
        return "checksums OK"
    return "no SHA256SUMS file; not verified"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    tmp = ROOT / "runs" / "_preflight"
    report_path = ROOT / "results" / f"preflight_{plan_path.stem}.json"
    log = ROOT / "results" / f"preflight_{plan_path.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    env = check_env()
    print(f"GPU: {env['gpu']} ({env['vram_gb']} GB, bf16={env['bf16']}) | torch {env['torch']} | "
          f"transformers {env['transformers']} | free disk {env['free_disk_gb']} GB")
    print(f"Data: {check_data(plan)}\n")

    report = {"env": env, "plan": str(plan_path), "runs": {}}
    if report_path.exists():                       # resume an interrupted preflight
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("env", {}).get("gpu") == env["gpu"]:
            report["runs"] = {k: v for k, v in old.get("runs", {}).items() if v.get("status") == "PASS"}
    defaults = {k: v for k, v in plan["defaults"].items() if not k.startswith("_")}

    for spec in plan["runs"]:
        name = spec["name"]
        args = {**defaults, **{k: v for k, v in spec.items() if k not in ("name", "eval") and not k.startswith("_")}}
        if name in report["runs"] and report["runs"][name].get("settings") == args:
            print(f"[{name}] PASS earlier with the same settings; skipped"); continue
        settings = dict(args)          # the run's real settings, before the short-test changes below
        # checkpoint after every 10 steps (a checkpoint is written after each dev score), so the
        # simulated power cut at step 15 must resume from step 10
        args.update(max_steps=30, eval_every=10, dev_limit=64, patience=50)
        if TEST_MODE:
            args.update(model="test-nllb-tiny" if "nllb" in args["model"] else
                        "test-gemma-tiny" if "gemma" in args["model"].lower() else "scratch-tiny",
                        device="cpu", precision="fp32", quant="none")
        rd = tmp / name
        shutil.rmtree(rd, ignore_errors=True)
        args["run_dir"] = str(rd)
        train = [sys.executable, str(SRC / "train_seq2seq.py")] + to_flags(args) + ["--longest_first"]
        print(f"[{name}] {args['model']} | batch {args.get('batch_size')} x {args.get('grad_accum', 1)}"
              f"{' | grad_ckpt' if args.get('grad_ckpt') else ''} ... ", end="", flush=True)
        res = {"model": args["model"], "batch_size": args.get("batch_size"), "grad_accum": args.get("grad_accum", 1),
               "grad_ckpt": bool(args.get("grad_ckpt")), "settings": settings}

        code1, out1, t1 = run(train + ["--stop_after_steps", "15"], log)
        if code1 != 3:
            res["status"] = "FAIL"
            if OOM.search(out1):
                res["problem"] = "out of GPU memory on the longest examples"
                res["fix"] = ("set \"grad_ckpt\": true" if not args.get("grad_ckpt") else
                              f"halve batch_size to {max(1, args['batch_size'] // 2)} and double grad_accum to "
                              f"{args.get('grad_accum', 1) * 2} (same effective batch)")
            else:
                res["problem"] = tail(out1)
            print("FAIL"); print(f"      {res['problem']}"); res.get("fix") and print(f"      fix: {res['fix']}")
            report["runs"][name] = res
            atomic_write_text(report_path, json.dumps(report, indent=2, ensure_ascii=False))
            shutil.rmtree(rd, ignore_errors=True)
            continue

        perf = re.compile(r"peak GPU memory ([\d.]+) GB \(training ([\d.]+), scoring ([\d.]+)\); ([\d.]+) s/step")
        m = perf.search(out1)
        if m:
            res.update(peak_gb_worst_case=float(m.group(1)), train_peak_gb=float(m.group(2)),
                       scoring_peak_gb=float(m.group(3)), sec_per_step_worst_case=float(m.group(4)))
        # the restart uses the run's ordinary batches: its speed is the typical one
        code2, out2, _ = run([a for a in train if a != "--longest_first"], log)
        resumed = "RESUMED at step" in out2
        m2 = perf.search(out2)
        if m2:
            res["peak_gb_worst_case"] = max(res.get("peak_gb_worst_case", 0), float(m2.group(1)))
            res["train_peak_gb"] = max(res.get("train_peak_gb", 0), float(m2.group(2)))
            res["scoring_peak_gb"] = max(res.get("scoring_peak_gb", 0), float(m2.group(3)))
            res["sec_per_step_typical"] = float(m2.group(4))
            # upper bound: the run goes all the way to max_steps; +12% for dev scoring and checkpoints
            res["hours_if_max_steps"] = round(res["sec_per_step_typical"] * int(settings.get("max_steps", 20000))
                                              * 1.12 / 3600, 1)
        if code2 != 0 or not resumed:
            res.update(status="FAIL", problem=("did not resume after the simulated power cut" if code2 == 0
                                               else tail(out2)))
            print("FAIL"); print(f"      {res['problem']}")
        else:
            ev = {**plan.get("eval", {}), **spec.get("eval", {}), "limit": 64}
            if TEST_MODE:
                ev["device"] = "cpu"
            code3, out3, t3 = run([sys.executable, str(SRC / "evaluate.py"), "--run_dir", str(rd), "--split", "test"]
                                  + to_flags(ev), log)
            if code3 != 0 or not (rd / "metrics_test.json").exists():
                res.update(status="FAIL", problem="evaluation failed: " + tail(out3))
                print("FAIL"); print(f"      {res['problem']}")
            else:
                res["status"] = "PASS"
                res["eval_seconds_64_items"] = round(t3, 1)
                rt = rd / "nllb_roundtrip.json"
                if (rd / "llm_roundtrip.json").exists():
                    r = json.loads((rd / "llm_roundtrip.json").read_text(encoding="utf-8"))
                    res["nllb_roundtrip"] = f"{r['failed']} of {r['checked']} texts changed by the tokenizer"
                if rt.exists():
                    r = json.loads(rt.read_text(encoding="utf-8"))
                    res["nllb_roundtrip"] = f"{r['failed']} of {r['checked']} texts changed"
                    res["nllb_stand_in_chars"] = len(json.loads((rd / "nllb_proxies.json").read_text(encoding="utf-8")))
                head = env["vram_gb"] - res.get("peak_gb_worst_case", 0)
                if head < 0.8:
                    if res.get("scoring_peak_gb", 0) >= res.get("train_peak_gb", 0):
                        fix = f"halve eval_batch_size to {max(1, int(args.get('eval_batch_size', 64)) // 2)}"
                    else:
                        fix = "halve batch_size and double grad_accum (same effective batch)"
                    res["warning"] = f"only {head:.1f} GB spare at worst case; {fix}"
                print(f"PASS  (peak {res.get('peak_gb_worst_case', '?')} GB: training {res.get('train_peak_gb', '?')}, "
                      f"scoring {res.get('scoring_peak_gb', '?')}; {res.get('sec_per_step_worst_case', '?')} s/step "
                      f"training, longest sentences; typical {res.get('sec_per_step_typical', '?')} s/step, "
                      f"at most ~{res.get('hours_if_max_steps', '?')} h if it runs to max_steps"
                      f"{', ' + res['nllb_roundtrip'] if 'nllb_roundtrip' in res else ''})")
                if "warning" in res:
                    print(f"      warning: {res['warning']}")
        report["runs"][name] = res
        atomic_write_text(report_path, json.dumps(report, indent=2, ensure_ascii=False))
        shutil.rmtree(rd, ignore_errors=True)

    shutil.rmtree(tmp, ignore_errors=True)
    bad = [n for n, r in report["runs"].items() if r.get("status") != "PASS"]
    print()
    if bad:
        print(f"NOT READY: {len(bad)} run(s) failed: {', '.join(bad)}. Apply the fixes above in {plan_path} "
              f"(before the real runs start), run preflight again, or send me {report_path.name} and {log.name}.")
        sys.exit(1)
    total = sum(r.get("hours_if_max_steps", 0) for r in report["runs"].values())
    print(f"ALL {len(report['runs'])} RUNS PASS. At most ~{total:.0f} GPU hours in all if every run goes to "
          f"max_steps (early stopping usually ends them sooner). Start the real runs with:")
    print(f"   python src/run_experiments.py {plan_path.as_posix()}")
    print(f"(report: {report_path})")


if __name__ == "__main__":
    main()
