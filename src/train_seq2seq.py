"""Train one Bangla <-> IPA model. Safe to kill at any moment: run the same command again
and it continues from the last checkpoint (same data order, same random state).

Example (Windows, from the repository folder):
  python src\\train_seq2seq.py --run_dir runs\\byt5s_all --model google/byt5-small ^
         --data data\\splits --batch_size 32 --max_steps 20000
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401  (must come before transformers)
from data import load_eval, load_train
from metrics import score
from models import build, LANGS
from gen_utils import generate_all, load_or_make_cap
from resumable import CheckpointManager, Timer, atomic_write_text, append_line_durable

SAFE_ON_RESUME = {"patience", "max_steps", "eval_batch_size", "ckpt_minutes", "keep_ckpts"}


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model", default="google/byt5-small")
    ap.add_argument("--data", default="data/splits")
    ap.add_argument("--langs", default="all", help="comma list or 'all'")
    ap.add_argument("--kinds", default="sent,dict", help="sent, dict or both")
    ap.add_argument("--directions", default="bn2ipa", help="bn2ipa, ipa2bn or both (comma list)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--optimizer", default="adafactor", choices=["adafactor", "adamw"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_src_len", type=int, default=320)
    ap.add_argument("--max_tgt_len", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=5, help="stop after N evals without improvement")
    ap.add_argument("--ckpt_minutes", type=float, default=15.0, help="checkpoint at least this often")
    ap.add_argument("--keep_ckpts", type=int, default=2)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (saves GPU memory)")
    ap.add_argument("--no_length_cap", action="store_true", help="turn off the output-length limit")
    ap.add_argument("--length_buckets", action="store_true",
                    help="batch examples of similar length together (less padding, ~1.5x faster); "
                         "batches are still drawn in random order")
    ap.add_argument("--seed", type=int, default=1)
    # LLMs (TranslateGemma / Gemma): LoRA settings; ignored by ByT5 and NLLB
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--quant", default="none", choices=["none", "4bit"], help="4bit = QLoRA (needs bitsandbytes)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stop_after_steps", type=int, default=0,
                    help="testing only: exit (like a power cut, no save) after this many steps")
    ap.add_argument("--dev_limit", type=int, default=0, help="preflight only: score only the first N dev items")
    ap.add_argument("--longest_first", action="store_true",
                    help="preflight only: start with the longest examples, to measure worst-case GPU memory")
    return ap.parse_args(argv)


def llm_opts(args):
    return {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "quant": args.quant}


def collate(batch, codec, max_src, max_tgt, with_targets=True):
    return codec.encode(batch, max_src, max_tgt, with_targets)


def decode(model, codec, examples, args, device, amp_dtype, cap, num_beams=1):
    out = generate_all(model, codec, examples, max_src_len=args.max_src_len, max_tgt_len=args.max_tgt_len,
                       cap=cap, batch_size=args.eval_batch_size, num_beams=num_beams, device=device,
                       amp_dtype=amp_dtype)
    return [out[i] for i in range(len(examples))]


BUCKET_BATCHES = 100   # length buckets: sort within chunks of this many batches


def batch_order(n, epoch, seed, bs, lengths=None):
    """Deterministic order: the same (seed, epoch) always gives the same batches.

    With `lengths` (length buckets): shuffle, cut into chunks of BUCKET_BATCHES batches, sort each chunk
    by length, cut it into batches, then shuffle the batches. Each batch then holds examples of similar
    length (little padding), while which examples meet and the batch order stay random."""
    rs = np.random.RandomState(seed * 100003 + epoch)
    perm = rs.permutation(n)
    if lengths is None:
        return [perm[i:i + bs] for i in range(0, n, bs)]
    batches = []
    chunk = bs * BUCKET_BATCHES
    for i in range(0, n, chunk):
        c = perm[i:i + chunk]
        c = c[np.argsort(lengths[c], kind="stable")]
        batches += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [batches[k] for k in rs.permutation(len(batches))]


def main(argv=None):
    args = get_args(argv)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "TRAIN_DONE").exists():
        print(f"[train] {run} already finished; nothing to do.")
        return 0

    # Settings are fixed at the first start. A resumed run must use the same ones, except for
    # SAFE_ON_RESUME (they do not change what was learned so far) and a new split of the same
    # effective batch (batch_size x grad_accum unchanged: each update still sees the same examples).
    # Every change is recorded in train_config.json under "changes".
    cfg_path = run / "train_config.json"
    cfg = {k: v for k, v in vars(args).items() if k not in ("stop_after_steps", "device", "dev_limit", "longest_first")}
    original_batch_size = args.batch_size     # batch size of checkpoints that do not record their own
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        changes = old.get("changes", [])
        for c in changes:
            if "batch_size" in c["diff"]:
                original_batch_size = c["diff"]["batch_size"][0]
                break
        else:
            original_batch_size = old.get("batch_size", args.batch_size)
        defaults = vars(get_args(["--run_dir", "_"]))
        diff = {k: (old.get(k, defaults.get(k)), v) for k, v in cfg.items() if old.get(k, defaults.get(k)) != v}
        unsafe = {k: d for k, d in diff.items() if k not in SAFE_ON_RESUME | {"batch_size", "grad_accum"}}
        if ("batch_size" in diff or "grad_accum" in diff) and \
                old["batch_size"] * old["grad_accum"] != args.batch_size * args.grad_accum:
            unsafe["batch_size x grad_accum"] = (old["batch_size"] * old["grad_accum"], args.batch_size * args.grad_accum)
        if unsafe:
            sys.exit(f"[train] {run} was started with different settings: {unsafe}. "
                     f"Use a new --run_dir or the original settings.")
        if diff:
            print(f"[train] settings changed on resume (allowed): {diff}")
            atomic_write_text(cfg_path, json.dumps({**cfg, "changes": changes + [
                {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "diff": diff}]}, indent=2))
    else:
        atomic_write_text(cfg_path, json.dumps(cfg, indent=2))

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    # TF32 for the float32 matrix work left outside bf16 autocast (no effect on bf16 itself)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    amp_dtype = None
    if device.type == "cuda" and args.precision == "bf16":
        amp_dtype = torch.bfloat16
    elif device.type == "cuda" and args.precision == "fp16":
        amp_dtype = torch.float16

    langs = LANGS if args.langs == "all" else args.langs.split(",")
    kinds = args.kinds.split(","); dirs = args.directions.split(",")
    data = Path(args.data)
    train = load_train(data / "train.jsonl", langs, kinds, dirs)
    dev = load_eval(data / "dev.jsonl", langs, kinds, dirs)
    if args.dev_limit:
        dev = dev[: args.dev_limit]
    print(f"[train] {len(train)} training pairs, {len(dev)} dev items, device={device}, precision={args.precision}")

    model, codec = build(args.model, args.dropout, run_dir=run, data_dir=data, llm=llm_opts(args))
    cap = None if args.no_length_cap else load_or_make_cap(run, train, codec)
    if cap:
        print(f"[train] output-length limit: target <= {cap['ratio']} x source + {cap['slack']}")
    if args.grad_ckpt:
        if hasattr(codec, "enable_grad_ckpt"):
            codec.enable_grad_ckpt(model)
        else:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
    if not getattr(codec, "placed", False):     # 4-bit models are already on the GPU
        model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]   # all of them, except for LoRA

    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False,
                        warmup_init=False)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01,
                                fused=device.type == "cuda")   # fused: one GPU kernel for all weights
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    ckpt = CheckpointManager(run, keep=args.keep_ckpts)
    state = ckpt.load_latest(model, opt, sched, scaler, map_location=device)
    if state is None:
        state = {"step": 0, "epoch": 0, "next_batch": 0, "best": -math.inf, "bad_evals": 0,
                 "train_seconds": 0.0}
        print("[train] starting fresh")
    else:
        ckpt_bs = state.get("batch_size", original_batch_size)
        if ckpt_bs != args.batch_size and args.length_buckets:
            sys.exit(f"[train] batch size cannot change ({ckpt_bs} -> {args.batch_size}) in a run with length "
                     f"buckets: the batches would hold different examples. Use batch_size {ckpt_bs}.")
        if ckpt_bs != args.batch_size:            # same examples, cut into batches of another size
            done = state["next_batch"] * ckpt_bs
            if done % args.batch_size:
                sys.exit(f"[train] cannot convert the data position: {done} examples done is not a multiple of "
                         f"the new batch size {args.batch_size}")
            state["next_batch"] = done // args.batch_size
            print(f"[train] batch size {ckpt_bs} -> {args.batch_size}: data position converted, same examples")
        print(f"[train] RESUMED at step {state['step']} (epoch {state['epoch']}, batch {state['next_batch']})")
    state["batch_size"] = args.batch_size

    log_path = run / "log.jsonl"
    timer = Timer(args.ckpt_minutes)
    t0 = time.time(); seconds_before = state["train_seconds"]
    steps_this_session = 0
    perf = {"train_s": 0.0, "train_peak": 0.0, "score_peak": 0.0}   # this session only

    def gpu_peak_and_reset():
        if device.type != "cuda":
            return 0.0
        g = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        return g

    def perf_line():
        perf["train_peak"] = max(perf["train_peak"], gpu_peak_and_reset())
        return (f"[train] peak GPU memory {max(perf['train_peak'], perf['score_peak']):.2f} GB "
                f"(training {perf['train_peak']:.2f}, scoring {perf['score_peak']:.2f}); "
                f"{perf['train_s'] / max(steps_this_session, 1):.3f} s/step training only")
    model.train()
    running = []
    lengths = None
    if args.length_buckets:
        lengths = np.array([codec.length(e["text"]) + codec.length(e["tgt"]) for e in train])
        print(f"[train] length buckets on: batches of similar length (sorted within {BUCKET_BATCHES} batches)")

    def snapshot():
        state["train_seconds"] = seconds_before + (time.time() - t0)
        ckpt.save(state["step"], model, opt, sched, scaler, state)
        timer.reset()

    finished_reason = None
    try:
        while finished_reason is None:
            batches = batch_order(len(train), state["epoch"], args.seed, args.batch_size, lengths)
            if args.longest_first and state["epoch"] == 0:
                by_len = sorted(range(len(train)), key=lambda i: -(codec.length(train[i]["text"]) + codec.length(train[i]["tgt"])))
                batches = [np.array(by_len[i:i + args.batch_size]) for i in range(0, len(by_len), args.batch_size)]
            # whole optimizer steps only, so a resume never lands in the middle of gradient accumulation
            usable = len(batches) - len(batches) % args.grad_accum
            while state["next_batch"] < usable:
                t_step = time.time()
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for k in range(args.grad_accum):
                    b = [train[i] for i in batches[state["next_batch"] + k]]
                    enc = collate(b, codec, args.max_src_len, args.max_tgt_len).to(device)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss = model(**enc).loss / args.grad_accum
                    (scaler.scale(loss) if scaler else loss).backward()
                    step_loss = step_loss + loss.detach()
                running.append(float(step_loss))
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                sched.step()
                perf["train_s"] += time.time() - t_step
                state["next_batch"] += args.grad_accum
                state["step"] += 1
                steps_this_session += 1

                if state["step"] % 100 == 0:
                    append_line_durable(log_path, json.dumps({"step": state["step"], "loss": round(float(np.mean(running)), 4),
                                                              "lr": sched.get_last_lr()[0], "time": time.strftime("%H:%M:%S")}))
                    print(f"[train] step {state['step']} loss {np.mean(running):.4f}")
                    running = []

                if state["step"] % args.eval_every == 0 or state["step"] >= args.max_steps:
                    perf["train_peak"] = max(perf["train_peak"], gpu_peak_and_reset())
                    hyps = decode(model, codec, dev, args, device, amp_dtype, cap)
                    perf["score_peak"] = max(perf["score_peak"], gpu_peak_and_reset())
                    m = score(hyps, [e["refs"] for e in dev])
                    improved = m["chrf++"] > state["best"]
                    if improved:
                        state["best"], state["bad_evals"] = m["chrf++"], 0
                        ckpt.save_best(model, {"step": state["step"], **m})
                    else:
                        state["bad_evals"] += 1
                    append_line_durable(log_path, json.dumps({"step": state["step"], "dev": m, "best": improved}))
                    print(f"[train] step {state['step']} dev {m} {'*best*' if improved else ''}")
                    snapshot()   # an eval is never redone after a cut
                    if state["bad_evals"] >= args.patience:
                        finished_reason = f"early stop: {args.patience} evals without improvement"
                    if state["step"] >= args.max_steps:
                        finished_reason = finished_reason or "reached max_steps"
                    if finished_reason:
                        break
                elif timer.due():
                    snapshot()
                    print(f"[train] checkpoint saved at step {state['step']}")

                if args.stop_after_steps and steps_this_session >= args.stop_after_steps:
                    if device.type == "cuda":
                        print(perf_line())
                    print(f"[train] simulated power cut after {steps_this_session} steps (no save)")
                    sys.stdout.flush()
                    import os
                    os._exit(3)
            if finished_reason is None:
                state["epoch"] += 1
                state["next_batch"] = 0
    except KeyboardInterrupt:
        snapshot()
        print(f"[train] stopped by user; saved at step {state['step']}. Run the same command to continue.")
        return 130

    state["train_seconds"] = seconds_before + (time.time() - t0)
    atomic_write_text(run / "TRAIN_DONE", json.dumps({"reason": finished_reason, "step": state["step"],
                                                      "best_dev_chrf++": state["best"],
                                                      "train_hours": round(state["train_seconds"] / 3600, 2)}, indent=2))
    print(f"[train] finished: {finished_reason}; best dev chrF++ {state['best']}")
    if device.type == "cuda":
        print(perf_line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
