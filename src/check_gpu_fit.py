"""Find the largest batch size that fits on this GPU for ByT5-small and ByT5-base.

  .venv\\Scripts\\python.exe src\\check_gpu_fit.py

Uses the longest real lengths in the data (300 source bytes, 200 target bytes), so the
numbers are worst case. Each finished test is saved to results/gpu_fit.jsonl, so if the
power cuts out, running it again skips the tests already done. Takes about 10-20 minutes
(the first run also downloads the models, ~1.2 GB for small and ~2.3 GB for base).
"""
import json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401  (must come before transformers)
from models import build_model
from safeio import append_line_durable

OUT = Path("results/gpu_fit.jsonl")
SRC_LEN, TGT_LEN = 304, 208
TESTS = [(m, gc, bs) for m in ("google/byt5-small", "google/byt5-base")
         for gc in (False, True) for bs in (64, 32, 16, 8)]


def one_test(name, grad_ckpt, bs):
    from transformers.optimization import Adafactor
    model, _ = build_model(name)
    if grad_ckpt:
        model.gradient_checkpointing_enable(); model.config.use_cache = False
    model.cuda().train()
    opt = Adafactor(model.parameters(), lr=1e-3, scale_parameter=False, relative_step=False)
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(3, 259, (bs, SRC_LEN), device="cuda")
    y = torch.randint(3, 259, (bs, TGT_LEN), device="cuda")
    times = []
    for _ in range(4):
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=y).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, opt, x, y
    torch.cuda.empty_cache()
    return {"ok": True, "peak_gb": round(peak, 2), "sec_per_step": round(sum(times[1:]) / 3, 3)}


def main():
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: PyTorch was installed without GPU support (see README, step 2).")
    gpu = torch.cuda.get_device_properties(0)
    total = gpu.total_memory / 2**30
    print(f"GPU: {gpu.name}, {total:.1f} GB, bf16 supported: {torch.cuda.is_bf16_supported()}")
    done = {}
    if OUT.exists():
        for line in OUT.read_bytes().split(b"\n"):
            try:
                r = json.loads(line.decode("utf-8")); done[(r["model"], r["grad_ckpt"], r["batch_size"])] = r
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    for key in TESTS:
        if key in done:
            continue
        m, gc, bs = key
        # skip a batch size if a smaller one already failed with the same settings
        if any(not r["ok"] for (m2, g2, b2), r in done.items() if m2 == m and g2 == gc and b2 <= bs):
            res = {"ok": False, "reason": "skipped: a smaller batch already ran out of memory"}
        else:
            print(f"testing {m} grad_ckpt={gc} batch={bs} ...", flush=True)
            try:
                res = one_test(m, gc, bs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); res = {"ok": False, "reason": "out of memory"}
        rec = {"model": m, "grad_ckpt": gc, "batch_size": bs, "gpu": gpu.name, **res}
        append_line_durable(OUT, json.dumps(rec))
        done[key] = rec
        print("   ", rec)

    print("\nRecommendation (largest batch that fits, leaving ~0.5 GB spare):")
    for m in ("google/byt5-small", "google/byt5-base"):
        for gc in (False, True):
            fits = [r for (m2, g2, _), r in done.items() if m2 == m and g2 == gc and r["ok"] and r["peak_gb"] < total - 0.5]
            if fits:
                b = max(fits, key=lambda r: r["batch_size"])
                print(f"  {m:20s} grad_ckpt={str(gc):5s} -> --batch_size {b['batch_size']} "
                      f"(peak {b['peak_gb']} GB, {b['sec_per_step']} s/step)")
            else:
                print(f"  {m:20s} grad_ckpt={str(gc):5s} -> does not fit even at batch 8")


if __name__ == "__main__":
    main()
