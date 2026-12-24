"""Score a trained run's BEST model on dev or test. Resumable: each prediction is appended to
preds_<split>.jsonl (with the item's index) as soon as its batch is done; a restart skips
the items already there.

  python src\\evaluate.py --run_dir runs\\w3_byt5s_multi --split test
Writes metrics_<split>.json (overall + per language + per kind) when complete.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401  (must come before transformers)
from data import load_eval, load_train
from gen_utils import generate_all, load_or_make_cap
from metrics import score
from models import LANGS, build
from resumable import CheckpointManager, atomic_write_text, append_line_durable


def read_done(path):
    done = {}
    if not path.exists():
        return done
    lines = []
    for line in path.read_bytes().split(b"\n"):     # raw bytes: a cut can split a multi-byte character
        if not line.strip():
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            break                                     # line cut by a power failure: redo from here
        if "idx" not in rec:                          # file from the old format: start over
            return {}
        done[rec["idx"]] = rec
        lines.append(json.dumps(rec, ensure_ascii=False))
    atomic_write_text(path, "".join(l + "\n" for l in lines))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="preflight only: score only the first N items")
    a = ap.parse_args(argv)

    run = Path(a.run_dir)
    out_metrics = run / f"metrics_{a.split}.json"
    if out_metrics.exists():
        print(f"[eval] {out_metrics} exists; nothing to do."); return 0
    cfg = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    langs = LANGS if cfg["langs"] == "all" else cfg["langs"].split(",")
    kinds, dirs = cfg["kinds"].split(","), cfg["directions"].split(",")
    data = Path(cfg["data"])
    items = load_eval(data / f"{a.split}.jsonl", langs, kinds, dirs)
    if a.limit:
        items = items[: a.limit]

    preds_path = run / f"preds_{a.split}.jsonl"
    done = read_done(preds_path)
    print(f"[eval] {len(items)} items, {len(done)} already predicted")

    if len(done) < len(items):
        device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                              (a.device if a.device != "auto" else "cpu"))
        amp = torch.bfloat16 if (device.type == "cuda" and cfg["precision"] == "bf16") else None
        llm = {"r": cfg.get("lora_r", 16), "alpha": cfg.get("lora_alpha", 32),
               "dropout": cfg.get("lora_dropout", 0.05), "quant": cfg.get("quant", "none")}
        model, codec = build(cfg["model"], cfg["dropout"], run_dir=run, data_dir=data, llm=llm)
        CheckpointManager(run).load_best_weights(model, map_location="cpu")
        if not getattr(codec, "placed", False):
            model.to(device)
        model.eval()
        cap = None
        if not cfg.get("no_length_cap", False):
            cap = load_or_make_cap(run, load_train(data / "train.jsonl", langs, kinds, dirs), codec)

        def save(pairs):
            for i, h in pairs:
                e = items[i]
                rec = {"idx": i, "language": e["language"], "kind": e["kind"], "direction": e["direction"],
                       "src": e["text"], "hyp": h, "refs": e["refs"]}
                append_line_durable(preds_path, json.dumps(rec, ensure_ascii=False))
                done[i] = rec
            print(f"[eval] {len(done)}/{len(items)}", flush=True)

        generate_all(model, codec, items, max_src_len=cfg["max_src_len"], max_tgt_len=cfg["max_tgt_len"],
                     cap=cap, batch_size=a.batch_size, num_beams=a.num_beams, device=device, amp_dtype=amp,
                     skip=set(done), on_batch=save)

    recs = [done[i] for i in range(len(items))]
    res = {"overall": {}, "by_language": defaultdict(dict), "by_kind": {}}
    for d in sorted({x["direction"] for x in recs}):
        sub = [x for x in recs if x["direction"] == d]
        res["overall"][d] = score([x["hyp"] for x in sub], [x["refs"] for x in sub])
        for lang in sorted({x["language"] for x in sub}):
            s = [x for x in sub if x["language"] == lang]
            res["by_language"][lang][d] = score([x["hyp"] for x in s], [x["refs"] for x in s])
        for k in sorted({x["kind"] for x in sub}):
            s = [x for x in sub if x["kind"] == k]
            res["by_kind"][f"{d}/{k}"] = score([x["hyp"] for x in s], [x["refs"] for x in s])
    res["num_beams"] = a.num_beams
    atomic_write_text(out_metrics, json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res["overall"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
