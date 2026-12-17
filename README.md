# FastText + BiLSTM Attention Pooling on 11-11.mn

Parameter-efficient Mongolian citizen complaint classification on the **11-11.mn** dataset using **FastText** embeddings and a **2-layer BiLSTM**, comparing four word-level pooling mechanisms (`E1`–`E4`).

[![Dataset](https://img.shields.io/badge/Dataset-Kaggle_11--11.mn-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)

> **Монгол товч тайлбар:** Энэхүү төсөл нь Монгол Улсын Засгийн газрын **11-11.mn** төвийн иргэдийн өргөдөл, гомдлын өгөгдлийг **FastText** (үгний хэсэг/subword түвшний дүрслэл) болон **2-давхар BiLSTM** ашиглан ангилж, дөрвөн өөр pooling механизмын (`Masked Mean`, `Additive Attention`, `Scaled Dot-Product Query`, `4-Head Query`) нарийвчлал ба параметрийн үр ашгийг харьцуулан судалсан болно.

---

## Motivation

Mongolian is an agglutinative, low-resource language where everyday citizen complaints frequently contain rich suffixes and informal typos. Rather than relying on heavy pretrained transformers, this repository evaluates a lightweight architecture tailored for modest compute budgets:

- **FastText embeddings** handle morphological variation and out-of-vocabulary typos via character n-grams.
- **2-layer BiLSTM** captures sequential context without heavy VRAM overhead.
- **Controlled pooling comparison (`E1`–`E4`)** isolates the effect of pooling capacity and query-based attention over token hidden states.

---

## Dataset

Data is sourced from the [Mongolian Government Agency 11-11.mn Dataset on Kaggle](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset).

- **Domain:** Public citizen complaints and service requests (Mongolian text).
- **Task:** Text classification *(update here with final target setup, e.g., complaint types / agency classification / binary setup, and exact train-val-test split sizes)*.
- **Preprocessing note:** Embeddings and vectorizers are fit strictly on the training split to prevent data leakage.

---

## Pooling Experiments (`E1`–`E4`)

All neural variants share the same FastText + 2-layer BiLSTM backbone and differ only in the pooling module (see `attention.py`).

| ID | Pooling Mechanism | Pooling Params | Macro-F1 | Accuracy | Notes |
|----|-------------------|---------------:|---------:|---------:|-------|
| `Baseline` | TF-IDF + SVM *(remove if in separate repo)* | — | — | — | Linear baseline |
| `E1` | Masked Mean Pooling | 0 | — | — | Parameter-free average over valid tokens |
| `E2` | Additive Attention | 90,600 | — | — | Learnable context vector scoring |
| `E3` | Scaled Dot-Product Query | 300 | — | — | Single learnable query vector |
| `E4` | 4-Head Query Attention | 361,500 | — | — | Includes 1,200 bias parameters |

---

## Project Structure

*(Illustrative layout — replace paths below with your actual repository tree.)*

```text
Fasttext-on-1111.mn/
├── src/
│   ├── attention.py        # E1–E4 pooling implementations
│   ├── dataset.py          # Data loading, cleaning, and splits
│   ├── model.py            # FastText + 2-layer BiLSTM classifier
│   └── train.py            # Training and evaluation entrypoint
├── notebooks/              # Exploratory analysis and error inspection
├── assets/                 # Figures (F1 comparison, attention heatmaps)
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone & install dependencies

```bash
git clone [https://github.com/enkush-3/Fasttext-on-1111.mn.git](https://github.com/enkush-3/Fasttext-on-1111.mn.git)
cd Fasttext-on-1111.mn
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare data

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset) and place the raw file(s) in your configured data directory (e.g., `data/raw/`).

### 3. Run training & evaluation

*(Replace command arguments with the exact CLI flags from your training script.)*

```bash
python train.py --pooling mean          # E1: Masked Mean
python train.py --pooling additive      # E2: Additive Attention
python train.py --pooling dot_query     # E3: Scaled Dot-Product Query
python train.py --pooling multihead     # E4: 4-Head Query Attention
```

---

## Results & Analysis

*(Add 2–4 concise bullet takeaways once final metrics are inserted — for example:)*

- Compare `E1` (0 pooling params) vs. `E2`–`E4` on minority classes and rare typos.
- Highlight attention entropy / weight concentration patterns across short vs. long complaints.
- Embed comparison chart here once exported:

```markdown
![Pooling comparison](docs/figures/pooling_comparison.png)
```

---

## References

- Yang et al. (2016) — Hierarchical / additive attention weighting
- Shen et al. (2018) — Attention-based sequence pooling
- Lee et al. (2019), Adhikari et al. (2019), Galassi et al. (2020) — Query/multi-head pooling and attention evaluation in NLP