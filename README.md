<div align="center">

# What Can a Small Elicited Corpus Teach a Translation Model?

### Bangla → IPA translation for eight low-resource languages of Bangladesh

**Abdullah Al Mazid Zomader** · BRAC University · 2026

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1beVxoY3p-lgoqh4tjOgeaolV_S4cKIXU/view?usp=drive_link)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Hugging%20Face-FFD21E)](https://huggingface.co/collections/big-boy-mazid/bangla-ipa-indigenous-mt)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.27-FF9D00)](https://github.com/huggingface/transformers)

![Languages](https://img.shields.io/badge/languages-8-7B61FF)
![Language families](https://img.shields.io/badge/families-Tibeto--Burman%20%C2%B7%20Austroasiatic%20%C2%B7%20Indo--Aryan-555)
![Training pairs](https://img.shields.io/badge/training%20pairs-14%2C609-0A7EA4)
![Best chrF++](https://img.shields.io/badge/best%20chrF%2B%2B-36.2-C8501E)
![Power-cut proof](https://img.shields.io/badge/%E2%9A%A1%20training-power--cut%20proof-F4B400)
[![Stars](https://img.shields.io/github/stars/matnos-lab-git/bangla-ipa-indigenous-mt?style=social)](https://github.com/matnos-lab-git/bangla-ipa-indigenous-mt)

<br>

<img src="figures/results.gif" width="88%" alt="Animated bar chart: test chrF++ of every system. Fine-tuned models (ByT5-large 36.2, NLLB-200 1.3B 35.7, NLLB-200 600M 35.1, ByT5-small 33.1, TranslateGemma 12B 31.6, TranslateGemma 4B 28.5) beat all baselines (Qwen2.5-14B few-shot 26.5, Qwen2.5-7B few-shot 25.1, retrieval 22.2, random 8.5).">

</div>

> [!IMPORTANT]
> **TL;DR:** With fewer than 2,000 pairs per language, fine-tuned models **do learn**: the best reaches 36.2 chrF++, far above random output (8.5), retrieval (22.2) and a prompted 14B LLM (26.5). But **no system translates usably**: on single words the best model is exactly right only 9% of the time, because **71% of the answer words never appear in the training data**. The bottleneck is the vocabulary the corpus collects, not the model.

---

## 🗺️ The question

Bangladesh has more than forty languages besides Bangla. Most of them have no standard writing system, little written text and no machine translation. A recently released corpus gives, for the first time, Bangla prompts translated into many of these languages and transcribed in the **International Phonetic Alphabet (IPA)**, but with fewer than 2,000 pairs per language.

**What can such a corpus teach a translation model, and what can't it?** We train byte-level (**ByT5**), massively multilingual (**NLLB-200**) and LLM-based (**TranslateGemma** with LoRA) systems from Bangla into eight languages, and compare them with honest baselines: random output, retrieval of the most similar training example, and prompted LLMs (**Qwen2.5**).

```mermaid
flowchart LR
    A["🇧🇩 Bangla prompt"] --> B["+ language tag<br/>e.g. garo_abeng"]
    B --> C["One model shared by<br/>all 8 languages<br/>ByT5 · NLLB · TranslateGemma"]
    C --> D["IPA transcription"]
    D --> E["chrF++ · CER · exact match<br/>+ memorisation check"]
```

## 🌏 The eight languages

| Language | Family | Train pairs | Test items | Best model's chrF++ (ByT5-large, mean of 3 runs) |
|---|---|---:|---:|---|
| Dhakaiya Urdu | Indo-Aryan | 1,666 | 202 | `███████████ ` 46.0 |
| Garo (A'beng) | Tibeto-Burman | 1,699 | 213 | `██████████▍ ` 43.4 |
| Santali | Austroasiatic | 1,564 | 202 | `██████████  ` 41.8 |
| Garo (Atong) | Tibeto-Burman | 1,707 | 212 | `█████████▋  ` 40.1 |
| Assamese | Indo-Aryan | 1,568 | 203 | `████████▊   ` 36.6 |
| Garo (Migam) | Tibeto-Burman | 1,721 | 211 | `██████▋     ` 27.6 |
| Kokborok (Tripura) | Tibeto-Burman | 1,567 | 203 | `██████▋     ` 27.5 |
| Marma (2 varieties) | Tibeto-Burman | 3,117 | 203 | `██████▏     ` 25.5 |
| **All eight** | | **14,609** | **1,649** | **36.2** |

## 🔍 Main findings

<table>
<tr>
<td width="50%" valign="top">

**✅ The models do learn.**
Every fine-tuned model beats every baseline. ByT5-large reaches **36.2 chrF++** (mean of three training runs), against 8.5 for random output, 22.2 for retrieval and 26.5 for Qwen2.5-14B prompted with similar examples.

**🤝 One shared model is essential.**
Separate per-language models in three languages answer **45–58%** of new sentences with a memorised training sentence. One model trained on all eight languages avoids this.

</td>
<td width="50%" valign="top">

**❌ But nothing translates usably.**
On genuine single words, the best model is exactly right only **9%** of the time. **71%** of the answer words never occur in training: on seen words it is right 24% of the time, on unseen words 3%.

**📦 The bottleneck is the data.**
Bigger and newer models gain little. What limits translation is how much distinct vocabulary the corpus collects.

</td>
</tr>
</table>

<div align="center">
<img src="figures/words.gif" width="80%" alt="Animation: of 323 single-word test items, 71% have an answer word never seen in training. ByT5-large is exactly right on 24.2% of seen words and 3.1% of unseen words.">
</div>

## 📊 Results

Test set, Bangla → IPA, all eight languages, 1,649 items. ↑ higher is better, ↓ lower is better.

| | System | chrF++ ↑ | CER ↓ | Exact % ↑ |
|---|---|---:|---:|---:|
| 🎲 | Random training answer | 8.5 | 107.3 | 0.0 |
| 🔎 | Nearest-neighbour retrieval | 22.2 | 81.7 | 2.0 |
| 💬 | Qwen2.5-7B, zero-shot | 5.8 | 89.7 | 0.1 |
| 💬 | Qwen2.5-7B, few-shot | 25.1 | 62.3 | 6.7 |
| 💬 | Qwen2.5-14B, few-shot | 26.5 | 61.4 | 8.7 |
| 🧩 | ByT5-small, 8 separate models (pooled) ³ | 28.8 | 65.3 | 11.0 |
| 🧩 | ByT5-small, one shared model ³ | 33.1 | 53.6 | 13.3 |
| 🧩 | ByT5-base, one shared model | 35.7 | 49.6 | **13.8** |
| 🏆 | **ByT5-large, one shared model** ³ | **36.2** | **49.3** | 13.3 |
| 🌐 | NLLB-200 600M | 35.1 | 50.9 | 13.4 |
| 🌐 | NLLB-200 1.3B | 35.7 | 50.2 | 12.8 |
| 🦙 | TranslateGemma 4B (LoRA) | 28.5 | 61.6 | 10.5 |
| 🦙 | TranslateGemma 12B (QLoRA) | 31.6 | 54.1 | 12.0 |

<sub>🎲🔎💬 baselines without training · 🧩 ByT5 (byte-level) · 🌐 NLLB-200 (multilingual) · 🦙 TranslateGemma (LLM + LoRA)<br>³ Mean of three training runs (seed standard deviation 0.28 chrF++ for ByT5-small, 0.19 for ByT5-large); other rows are single runs. The released ByT5-large model is the first run (36.4 chrF++).</sub>

Every number above, per run and per language, is in [`results/`](results): `results.csv` (every run), `rescore_test.csv` (all metrics, including BLEU and PFER), `baselines_test.json`, `word_analysis.json` (single-word analysis), and `results/runs/<run>/` (training settings, best dev score and per-language test scores).

<p align="center"><img src="figures/fig_sharing.png" width="48%" alt="Shared versus separate models"> <img src="figures/fig_words.png" width="48%" alt="Single-word accuracy"></p>

<details>
<summary><b>More figures from the paper</b></summary>
<br>
<p align="center"><img src="figures/fig_overview.png" width="90%" alt="Overview of the study"></p>
<p align="center"><img src="figures/fig_models.png" width="48%" alt="Model families compared"> <img src="figures/fig_curve.png" width="48%" alt="Learning curve"></p>
</details>

## 💡 Lessons for collecting data

What the results suggest for the next round of data collection:

1. **Collect breadth, not paradigms.** Models learn the template's verb tables well and cannot guess new everyday words. A few thousand distinct concepts per language would do more than any change of model.
2. **Tag varieties separately.** Marma's two varieties share one name but agree with each other at only 16 chrF++.
3. **Record transcription conventions and agreement.** Inconsistent spellings penalise correct outputs and blur the evaluation.
4. **Train one shared model, and check for memorised outputs.** Separate models fail silently in the languages that need help most. Counting outputs that copy a training answer is a cheap test that scores alone don't replace.

## 🤗 Trained models

All five are in one [Hugging Face collection](https://huggingface.co/collections/big-boy-mazid/bangla-ipa-indigenous-mt).

| Model | Hugging Face |
|---|---|
| 🏆 ByT5-large (best) | [`big-boy-mazid/byt5-large-bn2ipa-8lang`](https://huggingface.co/big-boy-mazid/byt5-large-bn2ipa-8lang) |
| NLLB-200 1.3B | [`big-boy-mazid/nllb-1.3b-bn2ipa-8lang`](https://huggingface.co/big-boy-mazid/nllb-1.3b-bn2ipa-8lang) |
| NLLB-200 600M | [`big-boy-mazid/nllb-600m-bn2ipa-8lang`](https://huggingface.co/big-boy-mazid/nllb-600m-bn2ipa-8lang) |
| TranslateGemma 4B, LoRA adapter | [`big-boy-mazid/translategemma-4b-bn2ipa-8lang-lora`](https://huggingface.co/big-boy-mazid/translategemma-4b-bn2ipa-8lang-lora) |
| TranslateGemma 12B, QLoRA adapter | [`big-boy-mazid/translategemma-12b-bn2ipa-8lang-qlora`](https://huggingface.co/big-boy-mazid/translategemma-12b-bn2ipa-8lang-qlora) |

Try the best one in a few lines:

```python
from transformers import AutoTokenizer, T5ForConditionalGeneration

repo = "big-boy-mazid/byt5-large-bn2ipa-8lang"
tok = AutoTokenizer.from_pretrained(repo)
model = T5ForConditionalGeneration.from_pretrained(repo)

# "<language> Bangla text"; languages: assamese, dhakaiya_urdu, garo_abeng, garo_attong,
# garo_megum, kokborok_tripura, marma, santali
x = tok(["<santali> আমি ভাত খাই"], return_tensors="pt")
print(tok.decode(model.generate(**x, num_beams=4, max_new_tokens=256)[0], skip_special_tokens=True))
```

> [!WARNING]
> These are research artefacts that show what this data can teach. They do not produce reliable translations, so don't use their output as one.

## 🗂️ Repository layout

```
src/            training, evaluation and data preparation (Python)
experiments/    one JSON file per batch of runs, with every setting used in the paper
scripts/        Windows launchers (preflight, run, resume after a power cut)
results/        all scores reported in the paper, per run and per language
figures/        the figures of the paper, and the animations in this README
paper/          LaTeX source of the paper (build with XeLaTeX)
data/           where the prepared data goes (not included, see data/README.md)
```

## 🔁 Reproducing the results

<details>
<summary><b>1. Set up</b> (Python 3.11–3.13, an NVIDIA GPU)</summary>

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.
</details>

<details>
<summary><b>2. Prepare the data</b></summary>

Get the corpus (see [`data/README.md`](data/README.md)), then:

```
.venv\Scripts\python.exe src\prepare_data.py --raw <folder with the 8 language folders> --out data
```

This cleans the IPA and Bangla text and makes one train/dev/test split shared by all languages (split by the Bangla prompt, so no prompt appears in two splits). `data/SHA256SUMS_splits.txt` lets you check that you got exactly our split.
</details>

<details>
<summary><b>3. Check what fits on your GPU, then train</b></summary>

```
.venv\Scripts\python.exe src\preflight.py experiments\week4_lab.json
.venv\Scripts\python.exe src\run_experiments.py experiments\week4_lab.json
```

Each file in `experiments/` is one batch of runs from the paper (for example `week4_lab.json`: ByT5-large and NLLB; `week5_lab.json`: TranslateGemma). Each finished run adds a row to `results/results.csv`.

The runs in the paper used one consumer GPU at a time (8–16 GB). TranslateGemma 12B needs 4-bit loading (`bitsandbytes`).
</details>

> [!TIP]
> **⚡ Power-cut proof.** Training can be stopped at any moment (power cut, Ctrl+C) and continues exactly where it left off. Checkpoints are saved atomically every 15–30 minutes, and a resumed run is bit-for-bit the same as an uninterrupted one. `scripts\resume_all.bat` restarts unfinished work and can be set to run at log-on.

## 📄 Building the paper

The LaTeX source is in [`paper/`](paper). It needs XeLaTeX (or LuaLaTeX), not pdfLaTeX, because the IPA and Bangla text need `fontspec`; the font is bundled in `paper/fonts/`. From the `paper` folder:

```
latexmk -xelatex main.tex
```

It also builds on Overleaf: upload the folder and set the compiler to XeLaTeX.

## 📚 Data

The data is not included in this repository. We use eight languages of the Multilingual Cloud Corpus (Rashid, 2026, [arXiv:2603.05272](https://arxiv.org/abs/2603.05272)); see [`data/README.md`](data/README.md) for how to get it and how it is prepared.

## 📝 Citation

```bibtex
@misc{zomader2026smallcorpus,
  title  = {What Can a Small Elicited Corpus Teach a Translation Model? An Empirical Study of
            Bangla-to-IPA Translation for Eight Low-Resource Languages of Bangladesh},
  author = {Zomader, Abdullah Al Mazid},
  year   = {2026},
  note   = {BRAC University},
  url    = {https://github.com/matnos-lab-git/bangla-ipa-indigenous-mt}
}
```

## 🙏 Acknowledgements

I am grateful to Dr. Farig Sadeque and Dr. Swakkhar Shatabda of BRAC University for their guidance and review, and to the speakers, linguists and transcribers who created the Multilingual Cloud Corpus.

## ⚖️ License

The code is released under the [MIT License](LICENSE). The trained models follow the licences of their base models (see each model card), and the corpus follows its own terms.

<div align="center">
<br>
<sub>If this helped you, a ⭐ helps others find it.</sub>
</div>
