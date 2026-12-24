"""Run a list of experiments; safe to restart at any time.

  python src\\run_experiments.py experiments\\week2_baselines.json

For each run in the file:
  - runs/<name>/DONE exists  -> skipped
  - otherwise: train (resumes itself) -> evaluate on test (resumes itself)
               -> one row appended to results/results.csv -> DONE written
A run that crashes (e.g. out of GPU memory) is marked FAILED with the error and the runner
moves on to the next run; it is retried the next time the runner starts.
"""
import argparse, csv, io, json, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401  (must come before transformers)
from safeio import append_line_durable, atomic_write_text

SRC = Path(__file__).resolve().parent
RESULT_COLS = ["name", "model", "langs", "kinds", "directions", "seed", "best_dev_chrf++", "train_hours",
               "test_bn2ipa_chrf++", "test_bn2ipa_cer", "test_bn2ipa_exact",
               "test_ipa2bn_chrf++", "test_ipa2bn_cer", "test_ipa2bn_exact", "finished"]


def to_flags(d):
    flags = []
    for k, v in d.items():
        if isinstance(v, bool):
            if v:
                flags.append(f"--{k}")
        else:
            flags += [f"--{k}", str(v)]
    return flags


class StopRequested(Exception):
    pass


def run_step(cmd):
    """Run one step. On Ctrl+C the child (train/evaluate) gets the same Ctrl+C and saves its
    progress; we wait for it to finish saving instead of killing it, then stop the runner."""
    p = subprocess.Popen(cmd)
    try:
        return p.wait()
    except KeyboardInterrupt:
        print("\n=== Ctrl+C: letting the current run save its progress. Please wait, don't close the window...",
              flush=True)
        while True:
            try:
                p.wait()
                break
            except KeyboardInterrupt:   # extra Ctrl+C presses: keep waiting
                continue
        raise StopRequested


def already_in_results(path, name):
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return any(row.get("name") == name for row in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", help="JSON file with 'defaults' and 'runs'")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--keep_step_ckpts", action="store_true",
                    help="keep the intermediate checkpoints of finished runs (default: delete them, keep best/)")
    a = ap.parse_args()

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    defaults = plan.get("defaults", {})
    results = Path(a.results)
    if not results.exists():
        buf = io.StringIO(); csv.writer(buf).writerow(RESULT_COLS)
        atomic_write_text(results, buf.getvalue())

    for spec in plan["runs"]:
        name = spec["name"]
        run_dir = Path(a.runs_root) / name
        if (run_dir / "DONE").exists():
            print(f"=== {name}: done, skipping"); continue
        print(f"=== {name}: running (resumes automatically if started before)")
        train_args = {**{k: v for k, v in defaults.items() if not k.startswith("_")},
                      **{k: v for k, v in spec.items() if k not in ("name", "eval") and not k.startswith("_")}}
        train_args["run_dir"] = str(run_dir)
        eval_args = {**plan.get("eval", {}), **spec.get("eval", {})}

        steps = [[sys.executable, str(SRC / "train_seq2seq.py")] + to_flags(train_args),
                 [sys.executable, str(SRC / "evaluate.py"), "--run_dir", str(run_dir), "--split", "test"] + to_flags(eval_args)]
        failed = None
        for cmd in steps:
            try:
                code = run_step(cmd)
            except StopRequested:
                print("=== Stopped. Saved progress is kept. Run the same command again to continue.")
                return 130
            if code != 0:
                failed = f"exit code {code} from {Path(cmd[1]).name} (see the console output above)"
                break
        if failed:
            run_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(run_dir / "FAILED", f"{time.strftime('%Y-%m-%d %H:%M')} {failed}\n")
            print(f"=== {name}: FAILED ({failed}); moving on"); continue

        td = json.loads((run_dir / "TRAIN_DONE").read_text(encoding="utf-8"))
        m = json.loads((run_dir / "metrics_test.json").read_text(encoding="utf-8"))["overall"]
        row = {"name": name, "model": train_args.get("model"), "langs": train_args.get("langs", "all"),
               "kinds": train_args.get("kinds", "sent,dict"), "directions": train_args.get("directions", "bn2ipa"),
               "seed": train_args.get("seed", 1), "best_dev_chrf++": td["best_dev_chrf++"],
               "train_hours": td["train_hours"], "finished": time.strftime("%Y-%m-%d %H:%M")}
        for d in ("bn2ipa", "ipa2bn"):
            for k in ("chrf++", "cer", "exact"):
                row[f"test_{d}_{k}"] = m.get(d, {}).get(k, "")
        if not already_in_results(results, name):
            buf = io.StringIO(); csv.DictWriter(buf, RESULT_COLS).writerow(row)
            append_line_durable(results, buf.getvalue())
        (run_dir / "FAILED").unlink(missing_ok=True)
        atomic_write_text(run_dir / "DONE", time.strftime("%Y-%m-%d %H:%M:%S"))
        if not a.keep_step_ckpts:      # finished: only the best model is still needed
            for p in (run_dir / "checkpoints").glob("step-*"):
                shutil.rmtree(p, ignore_errors=True)
        print(f"=== {name}: DONE")


if __name__ == "__main__":
    sys.exit(main())
