# 11-11.mn FastText + BiLSTM + Attention Pipeline

Монгол кирилл иргэдийн санал хүсэлтийг (`11-11.mn`) **Custom FastText (FT1) → 2-давхар Packed BiLSTM [300, 150] → Attention / Pooling (E1–E4)** архитектураар ангилах судалгаа болон inference pipeline.

---

## 1. Даалгавар ба Өгөгдөл

Эх өгөгдөл нь [`data/raw/1111_dataset.csv`](data/raw/1111_dataset.csv) бөгөөд [`config/preprocessing.toml`](config/preprocessing.toml) тохиргооны дагуу кодчилол сэргээх, HTML/URL цэвэрлэх, монгол кирилл шүүх (`min_text_len = 5`, `2–500` үг) болон SHA-256 баталгаажуулалт хийж хоёр даалгаварт бэлтгэнэ:

- **Binary (2 ангилал):** `Negative` (*Гомдол*, *Шүүмжлэл*) ба `Neutral` (*Санал хүсэлт*, *Өргөдөл*); *Талархал* ангиллыг хасна. Ангилал бүрд 10,000 мөр (нийт 20,000; Holdout хуваалт: `14,000 train / 2,000 val / 4,000 test`).
- **Agency12 (12 төрийн байгууллага):** УБЕГ, ЦЕГ, Сангийн яам, ТЕГ, НДЕГ, ЗТХЯ, МХЕГ, ХХЗХ, ЭХЯ, ШӨХТГ, ХХААХҮЯ, ХЗДХЯ (5-fold CV хуваалт бүрд: `7,452 train / 1,064 val / 2,129 test`).

---

## 2. Загварын Архитектур

Бүх тохиргоо [`config/train.toml`](config/train.toml)-д хадгалагдсан:

1. **Embedding (FT1 — Frozen):** Custom FastText Skip-gram (`sg=1`, `vector_size=300`, `window=5`, `negative=10`, `min_n=max_n=5`, `epochs=10`), сургалтын явцад царцаасан (`freeze_embedding=true`).
2. **Encoder:** 2-давхар packed Bidirectional LSTM (`hidden_sizes=[300, 150]`, `spatial_dropout=0.2`, `inter_layer_dropout=0.2`, `max_len=255`, LongText дээр `max_len=500`).
3. **Pooling / Attention хувилбарууд (4 загвар):**
   - **E1** — `MaskedMean`: padding-ийг хассан дундаж pooling
   - **E2** — `AdditiveAttention`: Bahdanau төрлийн additive attention (`dim=300`)
   - **E3** — `DotProductPooling`: суралцдаг query вектортой Scaled Dot-Product Attention (`dim=300`)
   - **E4** — `MultiheadQueryPooling`: 4 толгойтой Multi-Head Query Attention (`heads=4`, `dim=300`)
4. **Classifier Head:** `Linear(300 → 150) + ReLU + Dropout(0.5) + Linear(150 → num_classes)` (`Adam`, `lr=0.001`, `batch_size=32`, `epochs=50`, `patience=5`, `grad_clip_norm=1.0`).

---

## 3. Төслийн Бүтэц

```text
Fasttext-on-1111.mn/
├── main.py                       # Үндсэн CLI entrypoint (src/main.py руу дамжуулна)
├── predict.py                    # Таамаглалын CLI entrypoint (src/predict/predictor.py)
├── requirements.txt              # Python сангийн шаардлага
├── config/
│   ├── preprocessing.toml        # Өгөгдөл цэвэрлэх, хуваах, SHA-256 тохиргоо
│   ├── train.toml                # FastText FT1, BiLSTM, E1–E4, LongText тохиргоо
│   └── predict.toml              # Inference-ийн анхдагч тохиргоо
├── data/
│   └── raw/1111_dataset.csv      # Эх өгөгдөл
├── models/                       # Хадгалсан 8 шилдэг загварын checkpoint
│   ├── binary/{e1,e2,e3,e4}/     # Binary holdout шилдэг загварууд
│   └── agency12/{e1,e2,e3,e4}/   # Agency12 5-fold CV-ийн шилдэг fold загварууд
├── docs/
│   ├── paper/Fasttext-on-1111.mn.docx
│   ├── ppt/Fasttext-on-1111.mn.pptx
│   └── fasttext_embedding_comparison.png
├── scripts/
│   ├── _common.sh                # Python орчин сонгогч
│   ├── prepare.sh                # Өгөгдөл бэлтгэх
│   ├── smoke.sh                  # Dry-run / smoke шалгалт
│   ├── train.sh                  # Сургалт
│   ├── evaluate.sh               # Test үнэлгээ
│   ├── predict.sh                # Шинэ текст дээр таамаглал хийх
│   └── analyze.sh                # Post-hoc шинжилгээ ба тайлан
└── src/
    ├── main.py                   # CLI команд удирдлага
    ├── preprocessing/            # Текст цэвэрлэгээ, dataset хуваалт (cleaner, dataset, text)
    ├── models/                   # FastText builder, BiLSTM, Attention (E1–E4)
    ├── train/                    # Trainer, evaluation, experiment, reporting, longtext/
    ├── predict/                  # Inference болон checkpoint ачаалагч
    ├── analysis/                 # Summarize, length, fixed-length, attention diagnostics/temperature, paper_audit
    └── utils/                    # Config, I/O, logging, run_context
```

> **Тэмдэглэл:** Ажиллуулах үед үүсэх `data/processed/`, `artifacts/`, `outputs/`, `logs/` хавтаснууд `.gitignore`-т орсон бөгөөд шаардлагатай үед автоматаар үүснэ.

---

## 4. Хадгалсан Шилдэг Загварууд (`models/`)

`models/` хавтас дотор **2 даалгавар × 4 загвар = 8** шилдэг checkpoint (`best_model.pt`, `config.json`, `metrics.json`, `history.csv`) хадгалагдсан (`agency12` нь 5-fold CV-ээс validation Macro-F1 хамгийн өндөр гарсан fold-оор сонгогдсон):

| Task | Model | Протокол / Fold | Best Epoch | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **binary** | `E1` | Holdout | 9 | 0.7345 | 0.7343 | 0.7078 | 0.7076 |
| **binary** | `E2` | Holdout | 6 | 0.7380 | 0.7380 | 0.7135 | 0.7135 |
| **binary** | `E3` | Holdout | 6 | 0.7360 | 0.7358 | 0.7100 | 0.7096 |
| **binary** | `E4` | Holdout | 6 | **0.7420** | **0.7418** | **0.7145** | **0.7142** |
| **agency12** | `E1` | 5-fold CV (Fold 1) | 12 | **0.8741** | **0.8661** | — | — |
| **agency12** | `E2` | 5-fold CV (Fold 5) | 8 | 0.8665 | 0.8593 | — | — |
| **agency12** | `E3` | 5-fold CV (Fold 4) | 17 | 0.8703 | 0.8596 | — | — |
| **agency12** | `E4` | 5-fold CV (Fold 5) | 12 | 0.8675 | 0.8627 | — | — |

> **Анхаарах зүйл (FastText Embedding Cache):** `best_model.pt` файлууд нь хэмжээг бага байлгах үүднээс царцаасан `embedding.weight` матрицыг давхар хадгалдаггүй. Шинэ текст дээр `predict.sh` ажиллуулахын тулд харгалзах FastText embedding cache (`artifacts/embeddings/<task>/<protocol>/<spec_hash>/`) шаардлагатай тул цэвэр орчинд эхлээд `prepare.sh` ба `train.sh` ажиллуулж cache-аа үүсгэнэ.

---

## 5. Орчин Бэлтгэх

Python 3.11+ болон PyTorch шаардлагатай:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Хэрэв тусгай Python ашиглах бол `PYTHON_BIN=/path/to/python bash scripts/...` байдлаар өгч болно.)*

---

## 6. Ашиглах Командууд

### 1) Өгөгдөл бэлтгэх (`data/processed/`)
```bash
bash scripts/prepare.sh --task all
```

### 2) Dry-run / Smoke шалгалт
```bash
bash scripts/smoke.sh
```

### 3) Сургалт ба Үнэлгээ
```bash
# Binary — Holdout (E1–E4 бүх загвар)
bash scripts/train.sh --task binary --protocol holdout --model all --device auto
bash scripts/evaluate.sh --task binary --protocol holdout --model all --device auto

# Agency12 — 5-fold Cross-Validation
bash scripts/train.sh --task agency12 --protocol cv --model all --device auto
bash scripts/evaluate.sh --task agency12 --protocol cv --model all --device auto
```

Сургалтын гаралт `artifacts/<run_type>/<YYYY-MM>/<DD>/<NNN>/` хавтас дотор хадгалагдаж, хамгийн сүүлийн замыг `artifacts/<run_type>/latest.json`-д бичнэ.

### 4) Шинэ текст дээр таамаглал хийх
```bash
# Хамгийн сүүлийн сургагдсан run-аас таамаглах
bash scripts/predict.sh --text "Эмнэлгийн үйлчилгээ удаашралтай байна." --task binary --model e4

# Тодорхой checkpoint хавтас зааж таамаглах (artifacts/embeddings бэлэн үед)
bash scripts/predict.sh --checkpoint models/binary/e4 --text "Эмнэлгийн үйлчилгээ удаашралтай байна."

# Файлаас уншиж таамаглах
bash scripts/predict.sh --file input.txt --task agency12 --model e1 --run-type cv
```

### 5) Нэмэлт тайлан, шинжилгээ ба LongText
```bash
# Нэгдсэн тайлан гаргах
python3 main.py report --task all --protocol holdout

# Post-hoc шинжилгээнүүд (summarize | length | fixed-length | petition-sensitivity |
# long-text-feasibility | percentile-feasibility | attention-diagnostics | attention-temperature)
bash scripts/analyze.sh summarize

# Binary LongText (max_len=500) CLI
python3 main.py longtext --help
```

---

## 7. Баримт бичиг ба Харьцуулалт

- Эрдэм шинжилгээний өгүүлэл: [`docs/paper/Fasttext-on-1111.mn.docx`](docs/paper/Fasttext-on-1111.mn.docx)
- Илтгэл (PPTX): [`docs/ppt/Fasttext-on-1111.mn.pptx`](docs/ppt/Fasttext-on-1111.mn.pptx)
- FastText embedding харьцуулалтын зураг: [`docs/fasttext_embedding_comparison.png`](docs/fasttext_embedding_comparison.png)
