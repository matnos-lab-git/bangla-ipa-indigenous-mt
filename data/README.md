# Data

The corpus is **not included** in this repository. This project uses eight languages of the **Multilingual Cloud Corpus**:

> Mohammad Mamun Or Rashid. 2026. *Oral to Web: Digitizing 'Zero Resource' Languages of Bangladesh.* arXiv:2603.05272.

Get the corpus from its authors and follow its terms of use.

## Expected layout

`src/prepare_data.py` reads one `*_full_archive_jsonl.jsonl` file per language:

```
<corpus folder>/
├── assamese/assamese_full_archive_jsonl.jsonl
├── dhakaiya_urdu/dhakaiya_urdu_full_archive_jsonl.jsonl
├── garo_abeng/garo_abeng_full_archive_jsonl.jsonl
├── garo_attong/garo_attong_full_archive_jsonl.jsonl
├── garo_megum/garo_megum_full_archive_jsonl.jsonl
├── kokborok_tripura/kokborok_tripura_full_archive_jsonl.jsonl
├── marma/marma_full_archive_jsonl.jsonl
└── santali/santali_full_archive_jsonl.jsonl
```

## Preparing it

```
python src/prepare_data.py --raw <corpus folder> --out data
```

This writes:

- `data/processed/`: the cleaned rows (`all_clean.jsonl`), the dropped rows with the reason for each (`dropped.jsonl`), and a report (`prep_report.md`, `stats.json`).
- `data/splits/`: `train.jsonl`, `dev.jsonl`, `test.jsonl`, and `SHA256SUMS`.

In our run, 18,667 rows became 18,249: we dropped 269 audio-only recordings, 76 rows with no usable IPA and 73 exact duplicates. The split is made by the Bangla prompt, so each prompt lands in the same split for every language and no prompt appears in two splits. That gave 14,609 training pairs, 1,578 dev items and 1,649 test items. 413 dev and test items have more than one correct IPA (mostly Marma, recorded from two speakers); scoring uses the closest one.

To check that you got exactly our split, compare `data/splits/SHA256SUMS` with [`SHA256SUMS_splits.txt`](SHA256SUMS_splits.txt).

The cleaning rules are in `src/ipa_clean.py`.

The learning-curve runs (`experiments/week6_learning_curve.json`) use 25%, 50% and 75% subsets of the training split in `data/splits_lc25`, `data/splits_lc50` and `data/splits_lc75`.
