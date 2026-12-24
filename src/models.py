"""Models and their 'codecs' (how text becomes model input and output).

Two families share one training loop:
  ByteCodec  - ByT5 (google/byt5-small/base/large) and small T5s trained from scratch.
               Raw UTF-8 bytes, so IPA symbols and Bangla letters are never 'unknown'.
               The language tag is plain text at the start of the input: "<garo_abeng> ...".
  NllbCodec  - NLLB-200 (facebook/nllb-200-distilled-600M, facebook/nllb-200-1.3B, ...).
               NLLB's vocabulary lacks many IPA symbols, so every character of our data that
               NLLB would turn into <unk> is added as a new token. Each of our 8 languages gets
               its own new language token (e.g. "__garo_abeng__"), used like NLLB's own
               language codes; Bangla uses NLLB's existing "ben_Beng".

Every codec offers the same calls:
  encode(batch, max_src, max_tgt, with_targets) -> tensors for the model
  generate(model, batch, ...) -> list of output strings
  length(text) -> length in the model's own units (for the output-length limit)
  group_key(example) -> examples with different keys must not share a generation batch
"""
import json
from pathlib import Path

import torch
from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

LANGS = ["assamese", "dhakaiya_urdu", "garo_abeng", "garo_attong",
         "garo_megum", "kokborok_tripura", "marma", "santali"]

# Small transformers trained from scratch (baselines and tests). Same byte vocabulary as ByT5.
SCRATCH = {
    "scratch-tiny":  dict(d_model=64,  d_ff=128,  num_layers=2, num_decoder_layers=1, num_heads=2, d_kv=32),
    "scratch-small": dict(d_model=256, d_ff=1024, num_layers=6, num_decoder_layers=4, num_heads=4, d_kv=64),
}


def is_nllb(name: str) -> bool:
    return "nllb" in name.lower()


def is_llm(name: str) -> bool:
    """Decoder-only LLMs fine-tuned with LoRA (TranslateGemma, Gemma 3)."""
    return "gemma" in name.lower()


# ======================================================================= ByT5 / scratch

class ByteCodec:
    family = "byte"
    cap_slack = 8          # output-length margin, in bytes

    def __init__(self):
        self.tok = ByT5Tokenizer()

    def source_text(self, ex):
        return ex["src"]                      # already "<lang> text" or "<lang> <ipa2bn> text"

    def length(self, text):
        return len(text.encode("utf-8")) + 1

    def group_key(self, ex):
        return 0

    def encode(self, batch, max_src, max_tgt, with_targets=True):
        enc = self.tok([self.source_text(b) for b in batch], max_length=max_src, truncation=True,
                       padding=True, return_tensors="pt")
        if with_targets:
            lab = self.tok([b["tgt"] for b in batch], max_length=max_tgt, truncation=True, padding=True,
                           return_tensors="pt").input_ids
            lab[lab == self.tok.pad_token_id] = -100
            enc["labels"] = lab
        return enc

    @torch.no_grad()
    def generate(self, model, batch, max_src, max_new_tokens, num_beams, device, amp_dtype):
        enc = self.encode(batch, max_src, 0, with_targets=False).to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams)
        return self.tok.batch_decode(out, skip_special_tokens=True)


# ======================================================================= NLLB-200

def lang_token(lang):
    return f"__{lang}__"


# Stand-in letters, tried in this order. Only ones that the real tokenizer reproduces exactly,
# and that never occur in our data, are used.
PROXY_POOL = ([chr(c) for c in range(0x03B1, 0x03CA)] +     # Greek lowercase
              [chr(c) for c in range(0x0430, 0x0450)] +     # Cyrillic lowercase
              [chr(c) for c in range(0x0561, 0x0587)] +     # Armenian lowercase
              [chr(c) for c in range(0x10D0, 0x10F1)])      # Georgian


class NllbCodec:
    """NLLB normalizes text (NFKC) and lacks many IPA symbols, so e.g. 'ʰ' would silently become 'h'.
    Every character that does not survive the tokenizer unchanged is swapped for a stand-in letter
    that does, and swapped back on output (see choose_proxies)."""
    family = "nllb"
    cap_slack = 3          # output-length margin, in word pieces
    BANGLA = "ben_Beng"

    def __init__(self, tokenizer, proxy_map):
        self.tok = tokenizer
        self.proxy = dict(proxy_map)
        self.unproxy = {v: k for k, v in self.proxy.items()}
        self.tok.add_tokens([lang_token(l) for l in LANGS], special_tokens=True)   # works in transformers 4 and 5
        self.lang_id = {l: self.tok.convert_tokens_to_ids(lang_token(l)) for l in LANGS}
        self.bn_id = self.tok.convert_tokens_to_ids(self.BANGLA)
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id

    def to_model(self, text):
        return "".join(self.proxy.get(ch, ch) for ch in text)

    def from_model(self, text):
        return "".join(self.unproxy.get(ch, ch) for ch in text)

    def _codes(self, ex):
        """(source language token id, target language token id)."""
        if ex["direction"] == "bn2ipa":
            return self.bn_id, self.lang_id[ex["language"]]
        return self.lang_id[ex["language"]], self.bn_id

    def _ids(self, text, max_len):
        return self.tok(self.to_model(text), add_special_tokens=False).input_ids[: max_len - 2]

    def length(self, text):
        return len(self.tok(self.to_model(text), add_special_tokens=False).input_ids) + 2

    def group_key(self, ex):
        return self._codes(ex)[1]           # one target language per generation batch

    def _pad(self, seqs, value):
        n = max(len(s) for s in seqs)
        return torch.tensor([s + [value] * (n - len(s)) for s in seqs])

    def encode(self, batch, max_src, max_tgt, with_targets=True):
        src = [[self._codes(b)[0]] + self._ids(b["text"], max_src) + [self.eos] for b in batch]
        ids = self._pad(src, self.pad)
        enc = {"input_ids": ids, "attention_mask": (ids != self.pad).long()}
        if with_targets:
            tgt = [[self._codes(b)[1]] + self._ids(b["tgt"], max_tgt) + [self.eos] for b in batch]
            enc["labels"] = self._pad(tgt, -100)
        return _Batch(enc)

    def decode_ids(self, ids):
        return self.from_model(self.tok.decode(ids, skip_special_tokens=True)).strip()

    @torch.no_grad()
    def generate(self, model, batch, max_src, max_new_tokens, num_beams, device, amp_dtype):
        keys = {self.group_key(b) for b in batch}
        assert len(keys) == 1, "NLLB batches must have one target language"
        enc = self.encode(batch, max_src, 0, with_targets=False).to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(**enc, forced_bos_token_id=keys.pop(), max_new_tokens=max_new_tokens,
                                 num_beams=num_beams)
        return [self.decode_ids(o) for o in out]


class _Batch(dict):
    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})


def _survives(tok, s):
    ids = tok(s, add_special_tokens=False).input_ids
    return bool(ids) and tok.unk_token_id not in ids and tok.decode(ids, skip_special_tokens=True).strip() == s


def choose_proxies(tok, texts):
    """Map every character of our data that the tokenizer cannot reproduce to a stand-in letter
    that it can. Deterministic for a given tokenizer and data."""
    chars = sorted(set("".join(texts)) - {" "})
    bad = [c for c in chars if not _survives(tok, c)]
    pool = [p for p in PROXY_POOL if p not in chars and _survives(tok, p)]
    if len(pool) < len(bad):
        raise SystemExit(f"[nllb] only {len(pool)} usable stand-in letters for {len(bad)} characters")
    return dict(zip(bad, pool))


def roundtrip_check(codec, texts, limit=0.005):
    """Every training text must come back exactly after encode -> decode."""
    uniq = sorted(set(texts))
    fails = [t for t in uniq if codec.decode_ids(codec.tok(codec.to_model(t), add_special_tokens=False).input_ids)
             != " ".join(t.split())]
    rate = len(fails) / max(len(uniq), 1)
    return {"checked": len(uniq), "failed": len(fails), "rate": round(rate, 5), "examples": fails[:5],
            "ok": rate <= limit}



# ======================================================================= LLMs (LoRA / QLoRA)

LANG_NAMES = {"assamese": "Assamese", "dhakaiya_urdu": "Dhakaiya Urdu (the Urdu of Old Dhaka)",
              "garo_abeng": "Garo (A'beng dialect)", "garo_attong": "Garo (Atong dialect)",
              "garo_megum": "Garo (Megam dialect)", "kokborok_tripura": "Kokborok (Tripura)",
              "marma": "Marma", "santali": "Santali"}


class LlmCodec:
    """Gemma-3-style chat turns. Only the answer tokens are trained on (the prompt is masked):

        <bos><start_of_turn>user
        Translate the following Bangla text into Garo (A'beng dialect). Write it in the International
        Phonetic Alphabet (IPA).

        <Bangla text><end_of_turn>
        <start_of_turn>model
        <IPA text><end_of_turn>
    """
    family = "llm"
    cap_slack = 4          # output-length margin, in tokens

    def __init__(self, tokenizer, placed=False, token_type_ids=False):
        self.tok = tokenizer
        self.placed = placed                 # 4-bit models are put on the GPU when loaded
        self.tti = token_type_ids
        ids = tokenizer.convert_tokens_to_ids(["<start_of_turn>", "<end_of_turn>"])
        if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids:
            raise SystemExit("[llm] this tokenizer has no <start_of_turn>/<end_of_turn> tokens (not a Gemma chat model)")
        self.sot, self.eot = ids
        self.bos = tokenizer.bos_token_id
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        self._user = self._t("user\n")
        self._model = self._t("model\n")
        self._nl = self._t("\n")

    def _t(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    @staticmethod
    def instruction(ex):
        lang = LANG_NAMES.get(ex["language"], ex["language"])
        if ex["direction"] == "bn2ipa":
            return (f"Translate the following Bangla text into {lang}. "
                    f"Write it in the International Phonetic Alphabet (IPA).\n\n")
        return f"Translate the following {lang} text, written in the International Phonetic Alphabet (IPA), into Bangla.\n\n"

    def prompt_ids(self, ex, max_src):
        head = [self.bos] if self.bos is not None else []
        return (head + [self.sot] + self._user + self._t(self.instruction(ex)) + self._t(ex["text"])[:max_src]
                + [self.eot] + self._nl + [self.sot] + self._model)

    def length(self, text):
        return len(self._t(text)) + 1

    def group_key(self, ex):
        return 0

    def encode(self, batch, max_src, max_tgt, with_targets=True):
        prompts = [self.prompt_ids(b, max_src) for b in batch]
        if not with_targets:                                   # generation: pad on the left
            n = max(len(x) for x in prompts)
            ids = torch.tensor([[self.pad] * (n - len(x)) + x for x in prompts])
            mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in prompts])
            return _Batch({"input_ids": ids, "attention_mask": mask})
        seqs, labs = [], []
        for x, b in zip(prompts, batch):
            y = self._t(b["tgt"])[:max_tgt] + [self.eot]
            seqs.append(x + y); labs.append([-100] * len(x) + y)
        n = max(len(x) for x in seqs)
        enc = {"input_ids": torch.tensor([x + [self.pad] * (n - len(x)) for x in seqs]),
               "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in seqs]),
               "labels": torch.tensor([y + [-100] * (n - len(y)) for y in labs])}
        if self.tti:
            enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
        return _Batch(enc)

    def decode_ids(self, ids):
        ids = list(ids)
        if self.eot in ids:
            ids = ids[: ids.index(self.eot)]
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate(self, model, batch, max_src, max_new_tokens, num_beams, device, amp_dtype):
        enc = self.encode(batch, max_src, 0, with_targets=False).to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams, do_sample=False,
                                 eos_token_id=[self.eot, self.eos], pad_token_id=self.pad, use_cache=True)
        n = enc["input_ids"].shape[1]
        return [self.decode_ids(o[n:]) for o in out]

    @staticmethod
    def enable_grad_ckpt(model):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def llm_roundtrip_check(codec, texts, limit=0.005):
    uniq = sorted(set(texts))
    fails = [t for t in uniq if codec.tok.decode(codec._t(t), skip_special_tokens=True) != t]
    rate = len(fails) / max(len(uniq), 1)
    return {"checked": len(uniq), "failed": len(fails), "rate": round(rate, 5), "examples": fails[:5],
            "ok": rate <= limit}


def _build_llm(name, run_dir, data_dir, llm):
    llm = {"r": 16, "alpha": 32, "dropout": 0.05, "quant": "none", **(llm or {})}
    import inspect
    from peft import LoraConfig, get_peft_model
    if name.startswith("test-gemma"):
        tok, model = _test_gemma()
        placed = False
    else:
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        kw = {"dtype": torch.bfloat16}
        placed = llm["quant"] == "4bit"
        if placed:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
            kw["device_map"] = {"": 0}
        try:
            model = AutoModelForImageTextToText.from_pretrained(name, **kw)
        except (ValueError, KeyError):
            model = AutoModelForCausalLM.from_pretrained(name, **kw)
    for prm in model.parameters():
        prm.requires_grad_(False)
    # LoRA on the language model only (not the image encoder)
    targets = [n for n, mod in model.named_modules()
               if n.split(".")[-1] in LORA_TARGETS and "vision" not in n and "multi_modal" not in n]
    if not targets:
        raise SystemExit(f"[llm] no LoRA target layers found in {name}")
    model = get_peft_model(model, LoraConfig(r=llm["r"], lora_alpha=llm["alpha"], lora_dropout=llm["dropout"],
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model._save_trainable_only = True        # checkpoints hold the LoRA weights only (MBs, not GBs)
    base = model.get_base_model()
    codec = LlmCodec(tok, placed=placed, token_type_ids="token_type_ids" in inspect.signature(base.forward).parameters)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[llm] {name}: LoRA r={llm['r']} on {len(targets)} layers, {n_train / 1e6:.1f}M trainable of "
          f"{n_all / 1e9:.2f}B{' (4-bit)' if placed else ''}")
    if run_dir is not None:
        from safeio import atomic_write_text
        rt = Path(run_dir) / "llm_roundtrip.json"
        if not rt.exists():
            texts = []
            for line in open(Path(data_dir) / "train.jsonl", encoding="utf-8"):
                r = json.loads(line)
                texts += [r["bn"], r["ipa"]]
            report = llm_roundtrip_check(codec, texts)
            if not report["ok"]:
                raise SystemExit(f"[llm] {report['failed']} of {report['checked']} training texts do not survive the "
                                 f"tokenizer unchanged, e.g. {report['examples'][:2]}")
            atomic_write_text(rt, json.dumps(report, ensure_ascii=False, indent=2))
    return model, codec


def _test_gemma():
    """Gemma-3 architecture at toy size with a small byte-level tokenizer that has Gemma's chat tokens.
    For dry runs only; the preflight checks the real model and tokenizer."""
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig,
                              PreTrainedTokenizerFast, SiglipVisionConfig)
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(["<pad>", "<eos>", "<bos>", "<unk>"] + sorted(alphabet))}
    t = Tokenizer(BPE(vocab, [], unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
                                  unk_token="<unk>")
    tok.add_tokens(["<start_of_turn>", "<end_of_turn>"], special_tokens=True)
    n = len(tok) + 3                                     # + image tokens the config needs
    tc = Gemma3TextConfig(vocab_size=n, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=32, sliding_window=64,
                          max_position_embeddings=2048, pad_token_id=tok.pad_token_id,
                          bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    vc = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                            image_size=28, patch_size=14)
    cfg = Gemma3Config(text_config=tc, vision_config=vc, mm_tokens_per_image=4, image_token_index=n - 1,
                       boi_token_index=n - 2, eoi_token_index=n - 3)
    return tok, Gemma3ForConditionalGeneration(cfg)

# ======================================================================= factory

def build(name: str, dropout: float = 0.1, run_dir=None, data_dir=None, llm=None):
    """Return (model, codec). For NLLB, the stand-in letters are chosen once (with the real tokenizer,
    from the training data), round-trip checked, and saved in run_dir/nllb_proxies.json, so a
    resumed run or a later evaluation rebuilds exactly the same setup."""
    if is_llm(name):
        return _build_llm(name, run_dir, data_dir, llm)
    if not is_nllb(name):
        codec = ByteCodec()
        if name in SCRATCH:
            tok = codec.tok
            cfg = T5Config(vocab_size=len(tok), dropout_rate=dropout, feed_forward_proj="gated-gelu",
                           decoder_start_token_id=tok.pad_token_id, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id, tie_word_embeddings=False, **SCRATCH[name])
            return T5ForConditionalGeneration(cfg), codec
        return T5ForConditionalGeneration.from_pretrained(name, dropout_rate=dropout), codec

    tokenizer, model = _load_nllb(name, dropout)
    from safeio import atomic_write_text
    texts = []
    for line in open(Path(data_dir) / "train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        texts += [r["bn"], r["ipa"]]
    saved = Path(run_dir) / "nllb_proxies.json" if run_dir else None
    if saved is not None and saved.exists():
        proxy = json.loads(saved.read_text(encoding="utf-8"))
    else:
        proxy = choose_proxies(tokenizer, texts)
    codec = NllbCodec(tokenizer, proxy)
    if saved is not None and not saved.exists():
        report = roundtrip_check(codec, texts)
        atomic_write_text(Path(run_dir) / "nllb_roundtrip.json", json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(f"[nllb] {report['failed']} of {report['checked']} training texts do not survive the "
                             f"tokenizer unchanged, e.g. {report['examples'][:2]}. See nllb_roundtrip.json.")
        atomic_write_text(saved, json.dumps(proxy, ensure_ascii=False, indent=1))
    print(f"[nllb] {len(proxy)} characters use stand-in letters; vocabulary +{len(LANGS)} language tokens")
    old_rows = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(max(old_rows, len(codec.tok)))   # never shrink
    _init_new_embeddings(model, codec, old_rows)
    return model, codec


def _load_nllb(name, dropout):
    if name.startswith("test-nllb"):          # tiny random NLLB-shaped model, for dry runs only
        return _test_nllb(dropout)
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, dropout=dropout)
    return tok, model


def _init_new_embeddings(model, codec, old_rows):
    """Rows of the new tokens start as the mean of the original embeddings (more stable than random)."""
    new_ids = sorted(i for i in codec.lang_id.values() if i >= old_rows)
    if not new_ids:
        return
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        emb[new_ids] = emb[:old_rows].mean(0)
    out = model.get_output_embeddings()
    if out is not None and out.weight.data_ptr() != emb.data_ptr():
        with torch.no_grad():
            out.weight[new_ids] = out.weight[:old_rows].mean(0)


def _test_nllb(dropout):
    """NLLB architecture at toy size, with a stand-in tokenizer that behaves like NLLB's where it
    matters (NFKC normalization, <unk> for unseen symbols, NLLB's special tokens). Built from the
    SentencePiece file in $IPA_MT_TEST_SPM. Used only by the dry run (the real NLLB cannot be
    downloaded there); the preflight checks the real tokenizer."""
    import os
    from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import Unigram
    from sentencepiece import sentencepiece_model_pb2 as pb
    from transformers import M2M100Config, M2M100ForConditionalGeneration, PreTrainedTokenizerFast
    m = pb.ModelProto(); m.ParseFromString(open(os.environ["IPA_MT_TEST_SPM"], "rb").read())
    specials = ["<s>", "<pad>", "</s>", "<unk>"]
    vocab = [(p, 0.0) for p in specials] + [(p.piece, p.score) for p in m.pieces if p.piece not in specials + ["<unk>"]]
    vocab += [("ben_Beng", 0.0), ("eng_Latn", 0.0)]
    t = Tokenizer(Unigram(vocab, unk_id=3, byte_fallback=False))
    t.normalizer = normalizers.NFKC()
    t.pre_tokenizer = pre_tokenizers.Metaspace()
    t.decoder = decoders.Metaspace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", pad_token="<pad>", eos_token="</s>",
                                  unk_token="<unk>")
    tok.add_tokens(["ben_Beng", "eng_Latn"], special_tokens=True)
    cfg = M2M100Config(vocab_size=len(tok), d_model=64, encoder_layers=2, decoder_layers=1,
                       encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=128,
                       decoder_ffn_dim=128, dropout=dropout, max_position_embeddings=512,
                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                       bos_token_id=tok.bos_token_id, decoder_start_token_id=tok.eos_token_id)
    return tok, M2M100ForConditionalGeneration(cfg)


# backwards-compatible helper used by older scripts
def build_model(name: str, dropout: float = 0.1):
    model, codec = build(name, dropout)
    return model, codec.tok
