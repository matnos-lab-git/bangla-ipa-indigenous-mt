"""Generation shared by training (dev scores) and evaluation.

Output-length limit: from the training data we measure how long targets are relative to their
sources (99th percentile of target/source length, per direction and per kind: single
dictionary items vs sentences). An output may be at most
that ratio x its source length + a small margin. This stops a model from 'rambling': producing
long, fluent-looking text for a short input (seen with Garo Attong in week 2).
The ratio is computed once and saved in run_dir/length_cap.json, so it never changes for a run.
"""
import json, math
from pathlib import Path

import numpy as np

SLACK = 8          # default margin beyond ratio x source length (codecs set their own: bytes vs word pieces)
QUANTILE = 0.99   # sanity-checked on week-2 outputs; re-justify on dev data for the paper


def compute_length_cap(train_examples, codec):
    caps = {}
    for key in sorted({f'{e["direction"]}/{e["kind"]}' for e in train_examples}):
        r = [codec.length(e["tgt"]) / codec.length(e["text"]) for e in train_examples
             if f'{e["direction"]}/{e["kind"]}' == key]
        caps[key] = round(float(np.quantile(r, QUANTILE)), 4)
    return {"ratio": caps, "slack": getattr(codec, "cap_slack", SLACK), "quantile": QUANTILE}


def load_or_make_cap(run_dir, train_examples, codec):
    from safeio import atomic_write_text
    p = Path(run_dir) / "length_cap.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cap = compute_length_cap(train_examples, codec)
    atomic_write_text(p, json.dumps(cap, indent=2))
    return cap


def max_new_for(batch, codec, cap, max_tgt_len):
    if not cap:
        return max_tgt_len
    m = max(math.ceil(cap["ratio"].get(f'{e["direction"]}/{e["kind"]}', 10.0) * codec.length(e["text"]))
            + cap["slack"] for e in batch)
    return int(min(max_tgt_len, m))


def make_batches(examples, indices, codec, batch_size):
    """Group by target language (needed for NLLB), sort by source length, then chunk.
    Deterministic for a given set of indices."""
    order = sorted(indices, key=lambda i: (codec.group_key(examples[i]), codec.length(examples[i]["text"]), i))
    batches, cur, key = [], [], None
    for i in order:
        k = codec.group_key(examples[i])
        if cur and (k != key or len(cur) == batch_size):
            batches.append(cur); cur = []
        cur.append(i); key = k
    if cur:
        batches.append(cur)
    return batches


def generate_all(model, codec, examples, *, max_src_len, max_tgt_len, cap, batch_size, num_beams,
                 device, amp_dtype, skip=(), on_batch=None):
    """Returns {index: output}. `skip` = indices already done (for resuming); `on_batch(pairs)` is
    called after each batch with [(index, output), ...] so callers can save progress."""
    was_training = model.training
    model.eval()
    todo = [i for i in range(len(examples)) if i not in set(skip)]
    out = {}
    for b in make_batches(examples, todo, codec, batch_size):
        batch = [examples[i] for i in b]
        hyps = codec.generate(model, batch, max_src_len, max_new_for(batch, codec, cap, max_tgt_len),
                              num_beams, device, amp_dtype)
        pairs = list(zip(b, hyps))
        out.update(pairs)
        if on_batch:
            on_batch(pairs)
    if was_training:
        model.train()
    return out
