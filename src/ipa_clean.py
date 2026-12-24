"""Cleaning rules for the Bangla source and the IPA target.

Every rule here was chosen after looking at the raw data (week 1 inspection).
Each function is pure: same input -> same output, so re-running is always safe.
"""
import re
import unicodedata as ud

# ---------------------------------------------------------------- IPA side

# Notes that transcribers typed into the IPA column instead of a transcription.
_NOTE_PAT = re.compile(r"(audio|sentence|seconds|timeline|repeated|N/A|n/a)", re.I)
_BENGALI = re.compile(r"[ঀ-৿]")
_BENGALI_COMMENT = re.compile(r"\([^)]*[ঀ-৿][^)]*\)")   # "(এখানে ...)"
_PUNCT_GROUP = re.compile(r"\(\s*[.,?!:;।]+\s*\)")                 # "(.)" "(?)" "(,)"
_SENTENCE_PUNCT = re.compile(r"[.,?!:;।\"]")
_BRACKETS = re.compile(r"[\[\]{}]")
_WS = re.compile(r"\s+")
_DIGIT = re.compile(r"\d")


def split_variants(raw: str) -> list[str]:
    """'[a]/[b]', '[a] / [b]', '[a][b' -> ['[a]', '[b]']. One variant -> [raw]."""
    s = raw.strip()
    parts = re.split(r"\]\s*/\s*\[|\]\s*\[", s)
    return [p for p in parts if p.strip()]


def clean_ipa(raw: str) -> str | None:
    """Return a cleaned IPA string, or None if the cell is not a transcription."""
    if raw is None:
        return None
    s = ud.normalize("NFC", raw)
    s = _BENGALI_COMMENT.sub(" ", s)
    if _NOTE_PAT.search(s) or _BENGALI.search(s):
        return None
    s = _PUNCT_GROUP.sub(" ", s)
    s = _BRACKETS.sub(" ", s)
    s = s.replace("(", " ").replace(")", " ")
    s = _SENTENCE_PUNCT.sub(" ", s)   # also drops '.' syllable marks: used inconsistently across languages
    s = s.replace("/", " ")
    s = s.lower()                     # 'K̚', 'Kʰ', 'I' are typos for lowercase letters
    s = s.replace("ʼ", "'")           # one stray modifier apostrophe -> the Garo apostrophe
    s = _WS.sub(" ", s).strip()
    if not s or _DIGIT.search(s):
        return None
    return s


def clean_ipa_variants(raw: str) -> list[str]:
    """All usable variants of one IPA cell, cleaned and de-duplicated in order."""
    out = []
    for v in split_variants(raw or ""):
        c = clean_ipa(v)
        if c and c not in out:
            out.append(c)
    return out


# ---------------------------------------------------------------- Bangla side

_ANIMACY = re.compile(r"^\s*\[(প্রাণিবাচক|অপ্রাণিবাচক)\]\s*-?\s*")
_SPEAKER = re.compile(r"^\s*[^:।?!]{1,25}?:\s*")          # "নিপা: ", "কৃষক ১: "
_NUMBERING = re.compile(r"^\s*[০-৯0-9]+\s*[।.)]\s*")      # "১০। "


def clean_bangla(raw: str) -> tuple[str, str | None]:
    """Return (clean_text, animacy) where animacy is 'animate', 'inanimate' or None."""
    s = ud.normalize("NFC", raw or "")
    animacy = None
    m = _ANIMACY.match(s)
    if m:
        animacy = "animate" if m.group(1) == "প্রাণিবাচক" else "inanimate"
        s = s[m.end():]
    s = _NUMBERING.sub("", s)
    s = _SPEAKER.sub("", s)
    s = _WS.sub(" ", s).strip()
    return s, animacy


if __name__ == "__main__":
    tests = [
        "[matt͡ʃʰa maŋsa aɾɔ wak]",
        "hælo (,) t̪ɛ̯ikʰo bai̯a (?)",
        "eʈo ɦamo kart̪ɛ ɦɛʲ ost̪ad̪ d͡ʒi(.)",
        "[t̪ɔlod̪]/[t̪ɔllo͡i̯]",
        "audio of sentence no. 5 has repeated",
        "[gɛʔtɨm balwat͡ʃɨm] (এখানে 'তোমরা' এর পরিবর্তে 'সে' বলা হয়েছে)",
        "[ biɾɔK̚]",
        "[aŋa agand͡ʒa}",
        "[N/A]",
    ]
    for t in tests:
        print(repr(t), "->", clean_ipa_variants(t))
    for b in ["নিপা: হ্যালো, (নমস্কার)! ডাক্তার বলছেন?", "[অপ্রাণিবাচক]- এই দুইটি আসছে", "১০। বন কমে গেলে হাতি লোকালয়ে/ গ্রামে চলে আসে"]:
        print(b, "->", clean_bangla(b))
