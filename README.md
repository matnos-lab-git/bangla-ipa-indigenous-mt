# What Can a Small Elicited Corpus Teach a Translation Model?

**Bangla-to-IPA translation for eight low-resource languages of Bangladesh**

Code, results and figures for the paper *"What Can a Small Elicited Corpus Teach a Translation Model? An Empirical Study of Bangla-to-IPA Translation for Eight Low-Resource Languages of Bangladesh"* (Abdullah Al Mazid Zomader, BRAC University, 2026).

📄 **Paper:** [PDF on Google Drive](https://drive.google.com/file/d/1beVxoY3p-lgoqh4tjOgeaolV_S4cKIXU/view?usp=drive_link) · 🤗 **Models:** Hugging Face (coming soon)

![Overview](figures/fig_overview.png)

## In short

Bangladesh has more than forty languages besides Bangla. Most of them have no standard writing system and no machine translation. A recently released corpus gives, for the first time, Bangla prompts translated into many of these languages and transcribed in the International Phonetic Alphabet (IPA), but with fewer than 2,000 pairs per language.

This project asks what such a corpus can and cannot teach a translation model. We train byte-level (ByT5), multilingual (NLLB-200) and LLM-based (TranslateGemma with LoRA) systems from Bangla into eight languages, and compare them with random output, retrieval of the most similar training example, and prompted LLMs (Qwen2.5).

**Languages:** Assamese, Dhakaiya Urdu, Garo (A'beng, Atong, Megam), Kokborok (Tripura), Marma, Santali.

## Main findings

- **The models do learn.** The best system (ByT5-large) reaches **36.4 chrF++**, against 8.5 for random output, 22.2 for retrieval and 26.5 for a 14B LLM prompted with similar examples.
- **One shared model is essential.** Separate per-language models in three languages answer 45–58% of new sentences with a memorised training sentence. One model trained on all eight languages avoids this.
- **But no system produces usable translations.** On genuine single words, the best model is exactly right only 9% of the time, because **71% of the answer words never occur in the training data**. On words seen in training it is right 24% of the time; on unseen words, 3%.
- **The bottleneck is the data, not the model.** Larger and newer models gain little. What limits translation is how much vocabulary the corpus collects. The paper ends with concrete recommendations for future data collection.

## Results (test set, Bangla → IPA, all eight languages, 1,649 items)

| System | chrF++ ↑ | CER ↓ | Exact % ↑ |
|---|---:|---:|---:|
| Random training answer | 8.5 | 107.3 | 0.0 |
| Nearest-neighbour retrieval | 22.2 | 81.7 | 2.0 |
| Qwen2.5-7B, zero-shot | 5.8 | 89.7 | 0.1 |
| Qwen2.5-7B, few-shot | 25.1 | 62.3 | 6.7 |
| Qwen2.5-14B, few-shot | 26.5 | 61.4 | 8.7 |
| ByT5-small, 8 separate models (pooled) | 28.7 | 64.7 | 11.1 |
| ByT5-small, one shared model | 32.7 | 54.9 | 13.2 |
| ByT5-base, one shared model | 35.7 | 49.6 | 13.8 |
| **ByT5-large, one shared model** | **36.4** | **49.2** | 13.2 |
| NLLB-200 600M | 35.1 | 50.9 | **13.4** |
| NLLB-200 1.3B | 35.7 | 50.2 | 12.8 |
| TranslateGemma 4B (LoRA) | 28.5 | 61.6 | 10.5 |
| TranslateGemma 12B (QLoRA) | 31.6 | 54.1 | 12.0 |

Per-run numbers are in [`results/`](results): `results.csv` (every run), `rescore_test.csv` (all metrics, including BLEU and PFER), `baselines_test.json`, `word_analysis.json` (single-word analysis), and `results/runs/<run>/` (training settings, best dev score and per-language test scores for each run).

<p align="center"><img src="figures/fig_words.png" width="48%"> <img src="figures/fig_sharing.png" width="48%"></p>

## Repository layout

```
src/            training, evaluation and data preparation (Python)
experiments/    one JSON file per batch of runs, with every setting used in the paper
scripts/        Windows launchers (preflight, run, resume after a power cut)
results/        all scores reported in the paper, per run and per language
figures/        the figures of the paper
paper/          LaTeX source of the paper (build with XeLaTeX)
data/           where the prepared data goes (not included, see data/README.md)
```

## Reproducing the results

**1. Set up** (Python 3.11–3.13, an NVIDIA GPU):

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

**2. Prepare the data.** Get the corpus (see [`data/README.md`](data/README.md)), then:

```
.venv\Scripts\python.exe src\prepare_data.py --raw <folder with the 8 language folders> --out data
```

This cleans the IPA and Bangla text and makes one train/dev/test split shared by all languages (split by the Bangla prompt, so no prompt appears in two splits). `data/SHA256SUMS_splits.txt` lets you check that you got exactly our split.

**3. Check what fits on your GPU, then train:**

```
.venv\Scripts\python.exe src\preflight.py experiments\week4_lab.json
.venv\Scripts\python.exe src\run_experiments.py experiments\week4_lab.json
```

Each file in `experiments/` is one batch of runs from the paper (for example `week4_lab.json`: ByT5-large and NLLB; `week5_lab.json`: TranslateGemma). Each finished run adds a row to `results/results.csv`.

**Everything resumes.** Training can be stopped at any moment (power cut, Ctrl+C) and continues exactly where it left off: checkpoints are saved atomically every 15–30 minutes, and a resumed run is bit-for-bit the same as an uninterrupted one. `scripts\resume_all.bat` restarts unfinished work and can be set to run at log-on.

The runs in the paper used one consumer GPU at a time (8–16 GB). TranslateGemma 12B needs 4-bit loading (`bitsandbytes`).

## Building the paper

The LaTeX source is in [`paper/`](paper). It needs XeLaTeX (or LuaLaTeX), not pdfLaTeX, because the IPA and Bangla text need `fontspec`; the font is bundled in `paper/fonts/`. From the `paper` folder:

```
latexmk -xelatex main.tex
```

It also builds on Overleaf: upload the folder and set the compiler to XeLaTeX.

## Trained models

The five main models are on Hugging Face:

| Model | Hugging Face |
|---|---|
| ByT5-large (best) | `byt5-large-bn2ipa-8lang` (coming soon) |
| NLLB-200 1.3B | `nllb-1.3b-bn2ipa-8lang` (coming soon) |
| NLLB-200 600M | `nllb-600m-bn2ipa-8lang` (coming soon) |
| TranslateGemma 4B, LoRA adapter | `translategemma-4b-bn2ipa-8lang-lora` (coming soon) |
| TranslateGemma 12B, QLoRA adapter | `translategemma-12b-bn2ipa-8lang-qlora` (coming soon) |

They are research artefacts that show what this data can teach. They do not produce reliable translations.

## Data

The data is not included in this repository. We use eight languages of the Multilingual Cloud Corpus (Rashid, 2026, [arXiv:2603.05272](https://arxiv.org/abs/2603.05272)); see [`data/README.md`](data/README.md) for how to get it and how it is prepared.

## Citation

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

## Acknowledgements

I am grateful to Dr. Farig Sadeque and Dr. Swakkhar Shatabda of BRAC University for their guidance and review, and to the speakers, linguists and transcribers who created the Multilingual Cloud Corpus.

## License

The code is released under the [MIT License](LICENSE). The trained models follow the licences of their base models (see each model card), and the corpus follows its own terms.
