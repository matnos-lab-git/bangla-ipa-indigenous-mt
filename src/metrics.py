"""Scores for IPA (or Bangla) output against one or more correct answers.

- CER: character error rate = edit distance / reference length, using the closest reference.
- chrF++: sacrebleu CHRF(word_order=2), computed against the closest reference per item.
- exact: share of outputs identical to any reference.
"""
from sacrebleu.metrics import CHRF


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def closest_ref(hyp: str, refs: list[str]) -> tuple[str, int]:
    best = min(refs, key=lambda r: edit_distance(hyp, r) / max(len(r), 1))
    return best, edit_distance(hyp, best)


def score(hyps: list[str], refs: list[list[str]]) -> dict:
    assert len(hyps) == len(refs) and len(hyps) > 0
    chosen, errs, lens, exact = [], 0, 0, 0
    for h, rs in zip(hyps, refs):
        r, d = closest_ref(h, rs)
        chosen.append(r)
        errs += d
        lens += max(len(r), 1)
        exact += h in rs
    chrf = CHRF(word_order=2).corpus_score(hyps, [chosen]).score
    return {"chrf++": round(chrf, 2), "cer": round(100 * errs / lens, 2),
            "exact": round(100 * exact / len(hyps), 2), "n": len(hyps)}
