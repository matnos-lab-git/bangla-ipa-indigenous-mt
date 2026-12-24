"""Pack the lab results into one zip to carry home.

  python src/pack_results.py            -> lab_results_<date>.zip   (with the best models)
  python src/pack_results.py --no-models -> small zip without model weights
  python src/pack_results.py --plan experiments/week5_lab.json -> only the runs of that plan

Includes, per run: scores, predictions, logs, settings, and checkpoints/best (the best model,
needed later for translating the safety-benchmark prompts). Leaves out the intermediate
checkpoints (step-*), which are only needed to resume training on the lab PC.
"""
import argparse, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-models", action="store_true")
    ap.add_argument("--plan", help="pack only the runs named in this plan (plus results/)")
    a = ap.parse_args()
    only = None
    if a.plan:
        import json
        only = {r["name"] for r in json.loads(Path(a.plan).read_text(encoding="utf-8"))["runs"]}
    out = ROOT / f"lab_results_{time.strftime('%Y%m%d_%H%M')}.zip"
    n = size = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in sorted((ROOT / "results").rglob("*")) if (ROOT / "results").exists() else []:
            if p.is_file():
                z.write(p, p.relative_to(ROOT)); n += 1; size += p.stat().st_size
        for p in sorted((ROOT / "runs").rglob("*")) if (ROOT / "runs").exists() else []:
            rel = p.relative_to(ROOT)
            if not p.is_file() or "_preflight" in rel.parts:
                continue
            if only is not None and rel.parts[1] not in only:
                continue
            if "checkpoints" in rel.parts:
                i = rel.parts.index("checkpoints")
                if len(rel.parts) <= i + 1 or rel.parts[i + 1] != "best" or a.no_models:
                    continue
            z.write(p, rel); n += 1; size += p.stat().st_size
    print(f"{out.name}: {n} files, {size / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
