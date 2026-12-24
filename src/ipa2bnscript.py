"""Write IPA in Bangla letters, so that a Bangla reader can read the model's output aloud.

This is transliteration, not translation: the words stay in the indigenous language, only the
letters change (like writing Garo or Santali in Bangla script). It is rule-based and loses detail
that Bangla letters cannot show (e.g. the glottal stop is shown as an apostrophe, and ɨ/ɘ/ə fall
together with ই/অ). The model's real output and all scoring stay in IPA.

  python src/ipa2bnscript.py "aŋa maʔsu d͡ʒɨlna hammɨŋa"
"""
import sys
import unicodedata

HASANTA = "্"
CHANDRABINDU = "ঁ"
ANUSVARA = "ং"

# consonants: IPA (longest first) -> Bangla letter
CONS = {
    "t͡ʃʰ": "ছ", "d͡ʒʰ": "ঝ", "d͡ʒʱ": "ঝ", "t͡ʃ": "চ", "d͡ʒ": "জ", "t͡s": "চ", "d͡z": "জ",
    "t̪ʰ": "থ", "d̪ʰ": "ধ", "d̪ʱ": "ধ", "t̪": "ত", "d̪": "দ",
    "kʰ": "খ", "gʰ": "ঘ", "gʱ": "ঘ", "cʰ": "ছ", "ʈʰ": "ঠ", "ɖʰ": "ঢ", "ɖʱ": "ঢ", "tʰ": "ঠ", "dʰ": "ঢ",
    "pʰ": "ফ", "bʰ": "ভ", "bʱ": "ভ",
    "k": "ক", "g": "গ", "c": "চ", "ɟ": "জ", "ʒ": "জ", "z": "জ", "ʑ": "জ", "ɲ": "ঞ",
    "ʈ": "ট", "ɖ": "ড", "t": "ট", "d": "ড", "ɽ": "ড়", "ɳ": "ণ", "n": "ন",
    "p": "প", "f": "ফ", "ɸ": "ফ", "b": "ব", "v": "ভ", "m": "ম",
    "ɾ": "র", "r": "র", "ɹ": "র", "l": "ল", "ɭ": "ল",
    "ʃ": "শ", "ɕ": "শ", "ʂ": "ষ", "s": "স", "θ": "থ", "ð": "দ",
    "h": "হ", "ɦ": "হ", "x": "খ", "χ": "খ", "q": "ক",
    "ŋ": "ঙ", "j": "য়", "ʲ": "য়", "w": "ওয়", "ʷ": "ওয়",
}
# vowels: IPA -> (independent letter, sign after a consonant); "" = the inherent vowel of the consonant
VOW = {
    "a": ("আ", "া"), "æ": ("অ্যা", "্যা"),
    "ɔ": ("অ", ""), "ʌ": ("অ", ""), "ə": ("অ", ""), "ɘ": ("অ", ""), "ɜ": ("অ", ""),
    "o": ("ও", "ো"), "ʊ": ("উ", "ু"), "u": ("উ", "ু"), "ᵾ": ("উ", "ু"),
    "i": ("ই", "ি"), "ɪ": ("ই", "ি"), "ɨ": ("ই", "ি"),
    "e": ("এ", "ে"), "ɛ": ("এ", "ে"),
}
GLOTTAL = "’"
DROP = set("̤̬̺̰̯̆̽̊̋́̚ːˑˈʽ'ʰ")  # marks with no Bangla letter
NASAL = "̃"
_KEYS = sorted(CONS, key=len, reverse=True)


def _tokens(word):
    s = unicodedata.normalize("NFD", word)
    i, out = 0, []
    while i < len(s):
        for k in _KEYS:
            if s.startswith(unicodedata.normalize("NFD", k), i):
                out.append(("C", CONS[k])); i += len(unicodedata.normalize("NFD", k)); break
        else:
            ch = s[i]; i += 1
            if ch in VOW:
                out.append(("V", ch))
            elif ch == NASAL and out and out[-1][0] == "V":
                out[-1] = ("V", out[-1][1] + NASAL)
            elif ch == "ʔ":
                out.append(("Q", GLOTTAL))
            elif ch == "-":
                out.append(("Q", "-"))
            elif ch in DROP or unicodedata.combining(ch):
                continue
            else:
                out.append(("?", ch))
    return out


def word_to_bn(word):
    toks = _tokens(word)
    out = []
    for n, (kind, val) in enumerate(toks):
        nxt = toks[n + 1] if n + 1 < len(toks) else None
        prev = toks[n - 1] if n > 0 else None
        if kind == "C":
            if val == "ঙ" and (nxt is None or nxt[0] != "V") and not (nxt and nxt[1] in ("ক", "খ", "গ", "ঘ")):
                out.append(ANUSVARA); continue          # ŋ before a consonant or at the end: ং
            out.append(val)
            if nxt and nxt[0] == "C" and val not in ("য়", "ওয়"):
                out.append(HASANTA)                       # consonant cluster: যুক্তাক্ষর
        elif kind == "V":
            base, nasal = val[0], val.endswith(NASAL)
            ind, sign = VOW[base]
            after_cons = prev is not None and prev[0] == "C" and prev[1] not in ("য়",) and out and out[-1] != ANUSVARA
            if prev is not None and prev[0] == "C" and prev[1] == "য়":
                after_cons = True                         # য় takes vowel signs too (যা, য়ে)
            if base == "ɔ" and after_cons and prev[1] == "ওয়":
                sign = ""
            out.append(sign if after_cons else ind)
            if nasal:
                out.append(CHANDRABINDU)
        else:
            out.append(val)
    return "".join(out)


def ipa_to_bn(text):
    return " ".join(word_to_bn(w) for w in text.split())


def unknown_symbols(text):
    return {v for w in text.split() for k, v in _tokens(w) if k == "?"}


if __name__ == "__main__":
    for t in sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]:
        print(f"{t}\t{ipa_to_bn(t)}")
