"""Turn the split files into (source, target) examples.

Each example keeps:
  text      - the raw source text (Bangla for bn2ipa, IPA for ipa2bn)
  src       - the source with the language tag in front, used by ByT5:
                bn2ipa:  "<garo_abeng> এক বাঘ ও এক শুকর ..."
                ipa2bn:  "<garo_abeng> <ipa2bn> matt͡ʃʰa ..."
              (NLLB uses its own language tokens instead; see models.py)
  tgt/refs  - the target (training) or every correct answer (dev/test)
"""
import json


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def src_text(lang, direction, text):
    return f"<{lang}> {text}" if direction == "bn2ipa" else f"<{lang}> <ipa2bn> {text}"


def _ex(lang, kind, direction, text, **kw):
    return {"language": lang, "kind": kind, "direction": direction, "text": text,
            "src": src_text(lang, direction, text), **kw}


def load_train(path, langs, kinds, directions):
    ex = []
    for r in read_jsonl(path):
        if r["language"] not in langs or r["kind"] not in kinds:
            continue
        for d in directions:
            if d == "bn2ipa":
                ex.append(_ex(r["language"], r["kind"], d, r["bn"], tgt=r["ipa"]))
            else:
                ex.append(_ex(r["language"], r["kind"], d, r["ipa"], tgt=r["bn"]))
    return ex


def load_eval(path, langs, kinds, directions):
    """Dev/test items keep every correct answer in `refs`."""
    ex = []
    for r in read_jsonl(path):
        if r["language"] not in langs or r["kind"] not in kinds:
            continue
        for d in directions:
            if d == "bn2ipa":
                ex.append(_ex(r["language"], r["kind"], d, r["bn"], refs=r["refs"], bn=r["bn"]))
            else:
                ex.append(_ex(r["language"], r["kind"], d, r["refs"][0], refs=[r["bn"]], bn=r["bn"]))
    return ex
