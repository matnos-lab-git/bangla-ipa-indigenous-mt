"""Week 1: clean the raw corpus and build ONE train/dev/test split shared by all languages.

Usage (Windows):  python src\\prepare_data.py --raw <corpus folder> --out data

Resumable / idempotent: the script records a fingerprint of its inputs and settings in
data/manifest.json. If nothing changed and all outputs exist, it exits immediately.
Every output file is written to a temp name first and renamed when complete, so a power
cut can never leave a half-written split file behind.

Split rule: the split is decided by the cleaned Bangla text alone. The same Bangla sentence
is in the same split for every language, so no test sentence is ever seen in training
through another language. Sentences and dictionary items are split separately (80/10/10).
"""
import argparse, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401  (must come before transformers)
from ipa_clean import clean_bangla, clean_ipa_variants
from safeio import atomic_write_text

LANGS = ["assamese", "dhakaiya_urdu", "garo_abeng", "garo_attong",
         "garo_megum", "kokborok_tripura", "marma", "santali"]
SEED = 420
FRACS = (0.8, 0.1, 0.1)
VERSION = "prep-v1"   # bump when cleaning rules change -> forces a rebuild


def fingerprint(paths, extra):
    h = hashlib.sha256(json.dumps(extra, sort_keys=True).encode())
    for p in paths:   # content hash: same data gives the same fingerprint on any machine
        h.update(Path(p).name.encode())
        h.update(hashlib.sha256(Path(p).read_bytes()).digest())
    h.update(Path(__file__).read_bytes())
    h.update((Path(__file__).parent / "ipa_clean.py").read_bytes())
    return h.hexdigest()[:16]


def assign_splits(keys, seed):
    keys = sorted(keys)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    a, b = int(round(n * FRACS[0])), int(round(n * (FRACS[0] + FRACS[1])))
    return {k: ("train" if i < a else "dev" if i < b else "test") for i, k in enumerate(keys)}


def jsonl(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder that holds the 8 language folders")
    ap.add_argument("--out", default="data")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    inputs = [raw / l / f"{l}_full_archive_jsonl.jsonl" for l in LANGS]
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        sys.exit(f"Missing input files: {missing}")

    fp = fingerprint(inputs, {"version": VERSION, "seed": SEED, "fracs": FRACS})
    manifest = out / "manifest.json"
    outputs = [out / "splits" / f"{s}.jsonl" for s in ("train", "dev", "test")] + \
              [out / "processed" / "all_clean.jsonl", out / "processed" / "prep_report.md"]
    if not args.force and manifest.exists() and all(p.exists() for p in outputs):
        if json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") == fp:
            print(f"Up to date (fingerprint {fp}); nothing to do. Use --force to rebuild.")
            return

    # ---- load + clean
    kept, dropped = [], []
    raw_counts = Counter()
    for lang, path in zip(LANGS, inputs):
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            raw_counts[lang] += 1
            base = {"id": r.get("id"), "language": lang, "category": r.get("category"),
                    "topic_id": r.get("topic_id"), "district": r.get("district")}
            if r.get("category") == "spontaneous":
                dropped.append({**base, "reason": "spontaneous: audio only, no transcription"}); continue
            bn, animacy = clean_bangla(r.get("bangla") or "")
            if not bn:
                dropped.append({**base, "reason": "empty Bangla"}); continue
            refs = clean_ipa_variants(r.get("ipa") or "")
            if not refs:
                dropped.append({**base, "bn": bn, "ipa_raw": r.get("ipa"), "reason": "no usable IPA"}); continue
            kept.append({**base, "bn": bn, "bn_raw": r.get("bangla"), "animacy": animacy,
                         "en": (r.get("english") or "").strip(), "ipa": refs[0], "ipa_variants": refs,
                         "ipa_raw": r.get("ipa")})

    # exact duplicates (same language, Bangla and IPA) carry no new information
    seen, dedup = set(), []
    for r in kept:
        k = (r["language"], r["bn"], r["ipa"])
        if k in seen:
            dropped.append({k2: r[k2] for k2 in ("id", "language", "category", "bn")} | {"reason": "exact duplicate"})
            continue
        seen.add(k); dedup.append(r)
    kept = dedup

    # ---- split by Bangla text, separately for sentences and dictionary items
    cats = defaultdict(set)
    for r in kept:
        cats[r["bn"]].add(r["category"])
    kind = {bn: ("dict" if c == {"dictionary"} else "sent") for bn, c in cats.items()}
    split_of = {}
    for kd in ("sent", "dict"):
        split_of.update(assign_splits([bn for bn, k in kind.items() if k == kd], SEED))
    for r in kept:
        r["split"] = split_of[r["bn"]]
        r["kind"] = kind[r["bn"]]

    # ---- training file: one line per (row, IPA variant)
    train = []
    for r in kept:
        if r["split"] != "train":
            continue
        for v in r["ipa_variants"]:
            train.append({"language": r["language"], "kind": r["kind"], "bn": r["bn"], "ipa": v,
                          "animacy": r["animacy"], "district": r["district"], "id": r["id"]})

    # ---- dev/test files: one line per (language, Bangla), all IPA answers as references
    def grouped(split):
        g = {}
        for r in kept:
            if r["split"] != split:
                continue
            k = (r["language"], r["bn"])
            e = g.setdefault(k, {"language": r["language"], "kind": r["kind"], "bn": r["bn"],
                                 "refs": [], "animacy": r["animacy"], "ids": []})
            for v in r["ipa_variants"]:
                if v not in e["refs"]:
                    e["refs"].append(v)
            e["ids"].append(r["id"])
        return sorted(g.values(), key=lambda e: (e["language"], e["kind"], e["bn"]))

    dev, test = grouped("dev"), grouped("test")

    # ---- write everything atomically
    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "processed").mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "splits" / "train.jsonl", jsonl(train))
    atomic_write_text(out / "splits" / "dev.jsonl", jsonl(dev))
    atomic_write_text(out / "splits" / "test.jsonl", jsonl(test))
    atomic_write_text(out / "processed" / "all_clean.jsonl", jsonl(kept))
    atomic_write_text(out / "processed" / "dropped.jsonl", jsonl(dropped))

    # ---- report
    stats = report(raw_counts, kept, dropped, train, dev, test)
    atomic_write_text(out / "processed" / "prep_report.md", stats["markdown"])
    atomic_write_text(out / "processed" / "stats.json",
                      json.dumps({k: v for k, v in stats.items() if k != "markdown"}, ensure_ascii=False, indent=2))
    atomic_write_text(manifest, json.dumps({"fingerprint": fp, "version": VERSION, "seed": SEED}, indent=2))
    print(stats["markdown"])


def report(raw_counts, kept, dropped, train, dev, test):
    L = []
    L.append("# Data preparation report\n")
    L.append(f"Rows read: {sum(raw_counts.values())}. Kept: {len(kept)}. Dropped: {len(dropped)}.\n")
    L.append("## Dropped rows by reason\n")
    for reason, n in Counter(d["reason"] for d in dropped).most_common():
        L.append(f"- {reason}: {n}")
    L.append("\n## Split sizes per language\n")
    L.append("| language | train pairs | dev items | test items | train sent | train dict | dev sent | test sent |")
    L.append("|---|---|---|---|---|---|---|---|")
    per = {}
    for lang in LANGS:
        tr = [x for x in train if x["language"] == lang]
        dv = [x for x in dev if x["language"] == lang]
        ts = [x for x in test if x["language"] == lang]
        row = dict(train=len(tr), dev=len(dv), test=len(ts),
                   train_sent=sum(x["kind"] == "sent" for x in tr), train_dict=sum(x["kind"] == "dict" for x in tr),
                   dev_sent=sum(x["kind"] == "sent" for x in dv), test_sent=sum(x["kind"] == "sent" for x in ts))
        per[lang] = row
        L.append(f"| {lang} | {row['train']} | {row['dev']} | {row['test']} | {row['train_sent']} | "
                 f"{row['train_dict']} | {row['dev_sent']} | {row['test_sent']} |")
    L.append(f"| **total** | {len(train)} | {len(dev)} | {len(test)} | | | | |")
    # leakage check: no Bangla text in more than one split
    by_split = defaultdict(set)
    for r in kept:
        by_split[r["split"]].add(r["bn"])
    leak = len(by_split["train"] & by_split["dev"]) + len(by_split["train"] & by_split["test"]) + \
           len(by_split["dev"] & by_split["test"])
    L.append(f"\nLeakage check: Bangla texts found in more than one split = {leak} (must be 0).")
    multi = sum(len(x["refs"]) > 1 for x in dev + test)
    L.append(f"Dev/test items with more than one correct IPA answer: {multi}.")
    chars = Counter("".join(x["ipa"] for x in train))
    L.append(f"IPA characters in training targets: {len(chars)} distinct.")
    blen = [len(x["bn"].encode()) for x in train]; ilen = [len(x["ipa"].encode()) for x in train]
    L.append(f"Longest source / target in bytes (ByT5 length): {max(blen)} / {max(ilen)}.")
    return {"markdown": "\n".join(L) + "\n", "per_language": per, "leakage": leak,
            "max_src_bytes": max(blen), "max_tgt_bytes": max(ilen), "n_ipa_chars": len(chars)}


if __name__ == "__main__":
    main()
