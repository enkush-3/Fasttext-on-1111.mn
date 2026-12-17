# Fasttext-on-1111.mn

[Монгол](../README.md) · **English**

Parameter-efficient Mongolian citizen complaint classification on the Government of Mongolia **11-11.mn** dataset using frozen **Custom FastText (FT1)** embeddings and a **2-layer packed BiLSTM**, comparing four word-level pooling mechanisms (`E1`–`E4`) on accuracy, parameter efficiency, and attention weight behavior.

Across **224 verified runs** (128 main + 96 long-text), the parameter-free **E1 (Masked Mean)** baseline achieved **72.24 ± 0.96%** 3×5 CV Macro-F1 on Binary and **84.75 ± 1.05%** on Agency12 (fixed holdout **70.79%** and **85.98%**). Under paired statistical testing (`corrected paired t-test + Holm`), no attention pooling variant significantly outperformed `E1` (minimum Holm-adjusted `p = 0.9319`).

![Macro-F1 comparison and normalized attention entropy across E1–E4 on Binary and Agency12.](figures/pooling_comparison.png)

## Architecture

Mongolian is an agglutinative, low-resource language where citizen complaints frequently contain rich suffix morphology, informal abbreviations, and typos. Rather than relying on heavy pretrained transformers, this project uses a compact, controlled architecture: all four variants share a frozen **Custom FastText FT1** embedding (Skip-gram, 300d, 5-character n-grams) and a 2-layer **packed BiLSTM `[300, 150]`** (~2.39M trainable backbone parameters), differing only in the pooling module in [src/models/attention.py](../src/models/attention.py).

| ID | Pooling mechanism | Implementation | Pooling params | Notes |
| --- | --- | --- | ---: | --- |
| `E1` | Masked Mean Pooling | `MaskedMean` | 0 | Uniform average over non-padding tokens |
| `E2` | Additive Attention | `AdditiveAttention` | 90,600 | `Linear(300 → 300) + tanh + score` |
| `E3` | Scaled Dot-Product Query | `DotProductPooling` | 300 | Single learnable query vector (`1 / sqrt(300)`) |
| `E4` | 4-Head Query Attention | `MultiheadQueryPooling` | 361,500 | 4-head multi-head query attention |

## Key findings

- **Parameter efficiency.** Adding 300 to 361,500 pooling parameters on top of the [BiLSTM classifier](../src/models/bilstm.py) yielded no statistically significant Macro-F1 gain over `E1` across the 128 main runs (`min Holm p = 0.9319`).
- **Attention concentration and head collapse.** [Attention diagnostics](../src/analysis/attention_diagnostics/) show that `E3` remains nearly uniform on both tasks (normalized entropy `0.99–1.00`), whereas `E2` and `E4` concentrate sharply on Agency12 (entropy `0.46–0.49`). However, `E4`'s four heads exhibit high pairwise cosine similarity (**0.83–0.91** in CV; `0.9999` on Binary holdout), indicating limited head specialization, and flattening weights to uniform (`τ → ∞`) drops Agency12 Macro-F1 by **-14.37 pp** on `E4`—showing reliance on learned concentration without improving overall accuracy over `E1`.
- **Long text and embedding selection.** Across 96 long-text Binary runs (`max_len=500`, cutoffs `P50`–`P95`), attention pooling did not deliver consistent gains over `E1`. By contrast, domain-trained [Custom FastText FT1](../src/models/fasttext_builder.py) reached **85.41%** mean Macro-F1 on Agency12, substantially outperforming custom Word2Vec (`83.49%`) and pretrained FastText FT3 (`80.33%`).

## Setup and usage

The Bash launchers and Python CLI share one codebase. **Python 3.12+** is required.

```bash
git clone https://github.com/enkush-3/Fasttext-on-1111.mn.git
cd Fasttext-on-1111.mn
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run launchers from the repository root. Each script sources [scripts/_common.sh](../scripts/_common.sh) to resolve `.venv/` or `PYTHON_BIN` automatically.

| Task | Command from repository root | Description |
| --- | --- | --- |
| Clean and split dataset | `bash scripts/prepare.sh --task all` | Builds `data/processed/` with SHA-256 seals |
| Dry-run / smoke check | `bash scripts/smoke.sh` | Verifies splits and job plan without training |
| Train models | `bash scripts/train.sh --task binary --protocol holdout --model all` | Fits FastText cache and saves `best_model.pt` |
| Evaluate on test split | `bash scripts/evaluate.sh --task binary --protocol holdout --model all` | Computes Macro-F1, Accuracy, and confusion matrix |
| Predict on new text | `bash scripts/predict.sh --text "..." --task binary --model e4` | Outputs top-k labels and softmax probabilities |
| Run post-hoc analysis | `bash scripts/analyze.sh summarize` | Generates summary tables and figures |

### Saved checkpoints (`models/`)

The repository includes **8 best checkpoints**—four `Binary` holdout checkpoints and the highest validation Macro-F1 CV fold for each `Agency12` model.

| Path | Protocol / Fold | Best Epoch | Val Macro-F1 | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| [models/binary/e1/best_model.pt](../models/binary/e1/best_model.pt) | Holdout | 9 | 73.43% | 70.76% |
| [models/binary/e2/best_model.pt](../models/binary/e2/best_model.pt) | Holdout | 6 | 73.80% | 71.35% |
| [models/binary/e3/best_model.pt](../models/binary/e3/best_model.pt) | Holdout | 6 | 73.58% | 70.96% |
| [models/binary/e4/best_model.pt](../models/binary/e4/best_model.pt) | Holdout | 6 | 74.18% | 71.42% |
| [models/agency12/e1/best_model.pt](../models/agency12/e1/best_model.pt) | 5-fold CV (Fold 1) | 12 | 86.61% | — |
| [models/agency12/e2/best_model.pt](../models/agency12/e2/best_model.pt) | 5-fold CV (Fold 5) | 8 | 85.93% | — |
| [models/agency12/e3/best_model.pt](../models/agency12/e3/best_model.pt) | 5-fold CV (Fold 4) | 17 | 85.96% | — |
| [models/agency12/e4/best_model.pt](../models/agency12/e4/best_model.pt) | 5-fold CV (Fold 5) | 12 | 86.27% | — |

To avoid duplicating large frozen embeddings, `best_model.pt` omits `embedding.weight` ([src/train/trainer.py](../src/train/trainer.py)). Running inference with `--checkpoint models/binary/e4` requires the matching FastText cache under `artifacts/embeddings/`; on a fresh checkout, run `prepare.sh` and `train.sh` first to generate the cache.

### Code structure

| Module / Directory | Responsibility |
| --- | --- |
| [main.py](../main.py) and [src/main.py](../src/main.py) | Unified CLI dispatcher (`prepare`, `train`, `evaluate`, `report`, `predict`, `analysis`, `longtext`) |
| [predict.py](../predict.py) and [src/predict/](../src/predict/) | Verified checkpoint inference for CLI text or UTF-8 files |
| [config/](../config/) | Split TOML configs (`preprocessing.toml`, `train.toml`, `predict.toml`) |
| [scripts/](../scripts/) | Bash launchers for all pipeline stages |
| [src/preprocessing/](../src/preprocessing/) | Mongolian Cyrillic normalization, encoding repair, and leakage-checked splits |
| [src/models/](../src/models/) | Split-scoped FastText FT1 builder, 2-layer packed BiLSTM, and `E1`–`E4` pooling |
| [src/train/](../src/train/) | Training loop, early stopping, test evaluation, reporting, and [longtext/](../src/train/longtext/) pipeline |
| [src/analysis/](../src/analysis/) | Length analysis, attention diagnostics, temperature sweep, and paper audit tools |
| [src/utils/](../src/utils/) | TOML config loader, atomic I/O, SHA-256 fingerprints, numbered run allocator, logging |
| [docs/](.) | [Paper (PDF)](paper/Fasttext-on-1111.mn.pdf), [DOCX](paper/Fasttext-on-1111.mn.docx), [Slides (PPTX)](ppt/Fasttext-on-1111.mn.pptx), figures |

## Experimental results

### Main comparison (128 runs, `max_len=255`)

Macro-F1 (%) across 3×5 CV (15 folds) and the fixed holdout test split:

| Task | Model | 3×5 CV Macro-F1 (%) | Δ vs E1 (pp) | Fixed Holdout Macro-F1 (%) | Holdout Δ vs E1 (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Binary | `E1` | 72.24 ± 0.96 | +0.00 | 70.79 | +0.00 |
| Binary | `E2` | 71.82 ± 0.78 | -0.42 | 71.05 | +0.25 |
| Binary | `E3` | 72.33 ± 0.90 | +0.09 | 70.97 | +0.17 |
| Binary | `E4` | 72.17 ± 1.24 | -0.07 | 71.02 | +0.23 |
| Agency12 | `E1` | 84.75 ± 1.05 | +0.00 | 85.98 | +0.00 |
| Agency12 | `E2` | 84.60 ± 1.21 | -0.15 | 84.76 | -1.22 |
| Agency12 | `E3` | 84.37 ± 1.18 | -0.38 | 85.07 | -0.92 |
| Agency12 | `E4` | 84.29 ± 0.80 | -0.47 | 85.74 | -0.24 |

### Attention diagnostics and temperature sensitivity

Normalized entropy equals `1.0` for uniform weighting; lower values indicate sharper concentration on fewer tokens.

| Task | Model | CV Entropy | Holdout Entropy | Uniform (`τ → ∞`) CV Δ (pp) |
| --- | --- | ---: | ---: | ---: |
| Binary | `E1` | 1.0000 | 1.0000 | — |
| Binary | `E2` | 0.7364 | 0.7581 | -6.20 |
| Binary | `E3` | 0.9995 | 0.9994 | +0.01 |
| Binary | `E4` | 0.9579 | 0.9994 | -0.87 |
| Agency12 | `E1` | 1.0000 | 1.0000 | — |
| Agency12 | `E2` | 0.4645 | 0.5886 | -6.92 |
| Agency12 | `E3` | 0.9894 | 0.9913 | -0.27 |
| Agency12 | `E4` | 0.4892 | 0.4979 | -14.37 |

### Long-text study (96 runs, `max_len=500`) and embedding screening

In 5-fold CV on long Binary subsets (`P50` ≥ 28, `P75` ≥ 42, `P90` ≥ 67, `P95` ≥ 97 words), `E2` and `E3` dropped by `-2.67` and `-4.69 pp` relative to `E1` at `P90`; at `P95`, `E3` gained `+0.99 pp` in CV but fell `-2.13 pp` on holdout.

Embedding screening on Agency12 across `E1`–`E4`:

| Embedding | Configuration | Mean Macro-F1 (`E1`–`E4`) |
| --- | --- | ---: |
| `FT1` | Custom FastText Skip-gram (300d, `min_n=max_n=5`) | **85.41%** |
| `FT2` | Custom FastText variant 2 | 85.33% |
| `W2V` | Custom Word2Vec (no subword n-grams) | 83.49% |
| `FT3` | Pretrained FastText | 80.33% |

## Prepare data, train and evaluate

The raw dataset is sourced from the [Kaggle 11-11.mn Dataset](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset) and stored at [data/raw/1111_dataset.csv](../data/raw/1111_dataset.csv). Following [config/preprocessing.toml](../config/preprocessing.toml), preprocessing repairs mojibake encoding, strips HTML/URLs, filters Mongolian Cyrillic text (`min_text_len=5`, `2–500` words), and builds two verified cohorts:

- **Binary (20,000 rows):** `Negative` (*Гомдол*, *Шүүмжлэл*) vs. `Neutral` (*Санал хүсэлт*, *Өргөдөл*); *Талархал* is excluded. Holdout split: `14,000 train / 2,000 val / 4,000 test`.
- **Agency12 (13,306 rows):** 12 Mongolian government agencies (`10,645` development, `2,661` fixed test; each 5-fold CV split uses `7,452 train / 1,064 val / 2,129 test`).

FastText embeddings are fit strictly on each split's training corpus to prevent data leakage.

```bash
# 1. Prepare and SHA-256 seal the datasets
bash scripts/prepare.sh --task all

# 2. Train and evaluate (Binary Holdout and Agency12 5-fold CV)
bash scripts/train.sh --task binary --protocol holdout --model all --device auto
bash scripts/evaluate.sh --task binary --protocol holdout --model all --device auto

bash scripts/train.sh --task agency12 --protocol cv --model all --device auto
bash scripts/evaluate.sh --task agency12 --protocol cv --model all --device auto

# 3. Predict on new Mongolian text
bash scripts/predict.sh --text "Эмнэлгийн үйлчилгээ удаашралтай байна." --task binary --model e4

# 4. Reports and LongText CLI
python3 main.py report --task all --protocol holdout
python3 main.py longtext --help
```

Runtime outputs are written to date-numbered directories (`YYYY-MM/DD/NNN`) under `artifacts/`, `outputs/`, and `logs/`. See the full [research paper (PDF)](paper/Fasttext-on-1111.mn.pdf) and [presentation slides (PPTX)](ppt/Fasttext-on-1111.mn.pptx) for detailed analysis.

## References

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017) — *Enriching Word Vectors with Subword Information*, TACL (FastText)
- Yang, Z., Yang, D., Dyer, C., He, X., Smola, A., & Hovy, E. (2016) — *Hierarchical Attention Networks for Document Classification*, NAACL-HLT
- Shen, T., Zhou, T., Long, G., Jiang, J., Pan, S., & Zhang, C. (2018) — *DiSAN: Directional Self-Attention Network for RNN/RNN-Free Language Understanding*, AAAI
- Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019) — *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, ICML
- Adhikari, A., Ram, A., Tang, R., & Lin, J. (2019) — *Rethinking Complex Neural Network Architectures for Document Classification*, NAACL-HLT
- Galassi, A., Lippi, M., & Torroni, P. (2020) — *Attention in Natural Language Processing*, IEEE TNNLS
- [Kaggle 11-11.mn Dataset](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset)
