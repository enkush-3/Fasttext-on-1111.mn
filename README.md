# Fasttext-on-1111.mn

**Монгол** · [English](docs/README.en.md)

Монгол Улсын Засгийн газрын **11-11.mn** төвд ирсэн иргэдийн санал, өргөдөл, гомдлыг **Custom FastText (FT1)** болон **2-давхар Packed BiLSTM** ашиглан ангилж, үгийн түвшний дөрвөн pooling механизмын (`E1`–`E4`) нарийвчлал, параметрийн үр ашиг болон attention жингийн шинж чанарыг харьцуулан судалсан төсөл.

Нийт **224 баталгаажсан туршилт** (үндсэн 128 + урт бичвэрийн 96) хийхэд нэмэлт параметргүй **E1 (Masked Mean)** загвар `3×5 CV` үнэлгээгээр Binary дээр **72.24 ± 0.96%**, Agency12 дээр **84.75 ± 1.05%** Macro-F1 (тогтмол holdout дээр **70.79%** ба **85.98%**) үзүүлсэн. Хосолсон статистик шалгалтаар (`corrected paired t-test + Holm`) ямар ч attention хувилбар `E1`-ээс статистикийн хувьд ач холбогдолтой давамгайлаагүй (хамгийн бага Holm-adjusted `p = 0.9319`).

![Binary болон Agency12 дээрх E1–E4 загваруудын Macro-F1 болон Normalized Attention Entropy харьцуулалт.](docs/figures/pooling_comparison.png)

## Судалгааны загвар

Залгамжилмал бүтэцтэй, нөөц багатай монгол хэлний иргэдийн бичвэрт албан бус товчлол, үг үсгийн алдаа, нөхцөлийн хувирал түгээмэл тул том хэмжээний transformer-ийн оронд хөнгөн, хяналттай суурь архитектур ашигласан. Бүх дөрвөн загвар ижил царцаасан **FastText FT1** (Skip-gram, 300 хэмжээст, 5 тэмдэгтийн n-gram) болон 2-давхар **Packed BiLSTM `[300, 150]`** (~2.39 сая сургагдах үндсэн параметр) дээр суурилж, зөвхөн [src/models/attention.py](src/models/attention.py) дахь pooling давхаргаараа ялгагдана.

| ID | Pooling механизм | Хэрэгжүүлэлт | Pooling параметр | Онцлог |
| --- | --- | --- | ---: | --- |
| `E1` | Masked Mean Pooling | `MaskedMean` | 0 | Padding-ийг хассан жигд дундаж |
| `E2` | Additive Attention | `AdditiveAttention` | 90,600 | `Linear(300 → 300) + tanh + score` |
| `E3` | Scaled Dot-Product Query | `DotProductPooling` | 300 | Нэг суралцдаг query вектор (`1 / sqrt(300)`) |
| `E4` | 4-Head Query Attention | `MultiheadQueryPooling` | 361,500 | 4 толгойтой multi-head query attention |

## Гол дүгнэлтүүд

- **Параметрийн үр ашиг.** [BiLSTM ангилагч](src/models/bilstm.py) дээр 300-аас 361,500 хүртэлх нэмэлт attention параметр нэмсэн ч 128 үндсэн туршилтад `E1`-ийн дундаж Macro-F1-ийг статистикийн хувьд давж чадаагүй (`min Holm p = 0.9319`).
- **Attention жингийн төвлөрөл ба толгойн давхцал.** [Attention оношилгоогоор](src/analysis/attention_diagnostics/) `E3` нь хоёр даалгаварт бараг жигд тархалттай (энтропи `0.99–1.00`) үлдсэн бол `E2` болон `E4` нь Agency12 дээр цөөн түлхүүр үгэнд хүчтэй төвлөрсөн (энтропи `0.46–0.49`). Гэвч `E4`-ийн 4 толгой хоорондын cosine similarity **0.83–0.91** (Binary holdout дээр `0.9999`) буюу бие даасан үүрэг хуваарилалт багатай байсан бөгөөд температурыг жигд болгоход (`τ → ∞`) Agency12 дээр Macro-F1 **-14.37 нэгж хувь** унасан нь төвлөрөл нарийвчлалын өсөлт бус дотоод хамаарал үүсгэснийг харуулсан.
- **Урт бичвэр ба Embedding сонголт.** `max_len=500` урт бичвэрийн 96 туршилтад (`P50`–`P95`) attention тогтвортой давуу тал үзүүлээгүй. Харин тухайн домэйны корпус дээр сургасан [Custom FastText FT1](src/models/fasttext_builder.py) нь Agency12 дээр дундаж **85.41%** Macro-F1 үзүүлж, Word2Vec (`83.49%`) болон урьдчилан сургасан FastText FT3 (`80.33%`)-аас илт давуу гарсан.

## Суулгах ба ажиллуулах

Bash скриптүүд болон Python CLI нэг эх код ашиглана. **Python 3.12 буюу түүнээс дээш** хувилбар шаардлагатай.

```bash
git clone https://github.com/enkush-3/Fasttext-on-1111.mn.git
cd Fasttext-on-1111.mn
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Командуудыг төслийн үндсэн хавтсаас ажиллуулна. Бүх bash скрипт [scripts/_common.sh](scripts/_common.sh)-ийг дуудаж `.venv/` эсвэл `PYTHON_BIN` хувьсагчийн дагуу Python орчныг автоматаар сонгоно.

| Зорилго | Төслийн үндсэн хавтсаас ажиллуулах команд | Тайлбар |
| --- | --- | --- |
| Өгөгдөл цэвэрлэх, хуваах | `bash scripts/prepare.sh --task all` | `data/processed/` үүсгэж SHA-256 түгжинэ |
| Dry-run / smoke шалгалт | `bash scripts/smoke.sh` | Сургалт эхлүүлэхгүйгээр split ба төлөвлөгөө шалгана |
| Загвар сургах | `bash scripts/train.sh --task binary --protocol holdout --model all` | FastText cache болон `best_model.pt` үүсгэнэ |
| Test үнэлгээ хийх | `bash scripts/evaluate.sh --task binary --protocol holdout --model all` | Macro-F1, Accuracy, confusion matrix гаргана |
| Шинэ текст ангилах | `bash scripts/predict.sh --text "..." --task binary --model e4` | Top-k ангилал болон softmax магадлал буцаана |
| Шинжилгээ ба нэгтгэл | `bash scripts/analyze.sh summarize` | Post-hoc хүснэгт болон график гаргана |

### Хадгалсан загварын жин (`models/`)

Төсөлд `Binary` (holdout) болон `Agency12` (5-fold CV-ийн validation Macro-F1 хамгийн өндөр fold) тус бүрээс дөрвөн загварын нийт **8 шилдэг checkpoint** багтсан.

| Зам | Протокол / Fold | Best Epoch | Val Macro-F1 | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| [models/binary/e1/best_model.pt](models/binary/e1/best_model.pt) | Holdout | 9 | 73.43% | 70.76% |
| [models/binary/e2/best_model.pt](models/binary/e2/best_model.pt) | Holdout | 6 | 73.80% | 71.35% |
| [models/binary/e3/best_model.pt](models/binary/e3/best_model.pt) | Holdout | 6 | 73.58% | 70.96% |
| [models/binary/e4/best_model.pt](models/binary/e4/best_model.pt) | Holdout | 6 | 74.18% | 71.42% |
| [models/agency12/e1/best_model.pt](models/agency12/e1/best_model.pt) | 5-fold CV (Fold 1) | 12 | 86.61% | — |
| [models/agency12/e2/best_model.pt](models/agency12/e2/best_model.pt) | 5-fold CV (Fold 5) | 8 | 85.93% | — |
| [models/agency12/e3/best_model.pt](models/agency12/e3/best_model.pt) | 5-fold CV (Fold 4) | 17 | 85.96% | — |
| [models/agency12/e4/best_model.pt](models/agency12/e4/best_model.pt) | 5-fold CV (Fold 5) | 12 | 86.27% | — |

`best_model.pt` файлууд нь хэмжээг хэмнэх үүднээс царцаасан `embedding.weight` матрицыг давхар хадгалдаггүй ([src/train/trainer.py](src/train/trainer.py)). Шинэ текст дээр `--checkpoint models/binary/e4` ашиглан таамаглал хийх үед `artifacts/embeddings/` доторх харгалзах FastText cache шаардлагатай тул цэвэр орчинд эхлээд `prepare.sh` ба `train.sh` ажиллуулж cache-аа үүсгэнэ.

### Кодын бүтэц

| Модуль / Хавтас | Үүрэг |
| --- | --- |
| [main.py](main.py) болон [src/main.py](src/main.py) | Үндсэн CLI удирдлага (`prepare`, `train`, `evaluate`, `report`, `predict`, `analysis`, `longtext`) |
| [predict.py](predict.py) болон [src/predict/](src/predict/) | Шинэ текст болон UTF-8 файлаас баталгаажсан checkpoint-оор таамаглах |
| [config/](config/) | `preprocessing.toml`, `train.toml`, `predict.toml` тохиргооны файлууд |
| [scripts/](scripts/) | Сургалт, үнэлгээ, таамаглал, шинжилгээний bash командууд |
| [src/preprocessing/](src/preprocessing/) | Монгол кирилл нормчлол, кодчилол сэргээлт, leak-free split хуваалт |
| [src/models/](src/models/) | Split-scoped FastText FT1 builder, 2-давхар Packed BiLSTM, `E1`–`E4` pooling |
| [src/train/](src/train/) | Сургалтын давталт, early stopping, test үнэлгээ, тайлан болон [longtext/](src/train/longtext/) pipeline |
| [src/analysis/](src/analysis/) | Уртын шинжилгээ, attention оношилгоо, temperature scaling, өгүүлэл аудит |
| [src/utils/](src/utils/) | TOML уншигч, атомик I/O, SHA-256 fingerprint, дугаарласан run хавтас ба лог |
| [docs/](docs/) | [Өгүүлэл (PDF)](docs/paper/Fasttext-on-1111.mn.pdf), [DOCX](docs/paper/Fasttext-on-1111.mn.docx), [Илтгэл (PPTX)](docs/ppt/Fasttext-on-1111.mn.pptx), графикууд |

## Туршилтын үр дүн

### Үндсэн харьцуулалт (128 туршилт, `max_len=255`)

Хоёр даалгаварт 3×5 CV (15 fold) болон тогтмол holdout test дээрх Macro-F1 (%):

| Даалгавар | Загвар | 3×5 CV Macro-F1 (%) | Δ vs E1 (pp) | Fixed Holdout Macro-F1 (%) | Holdout Δ vs E1 (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Binary | `E1` | 72.24 ± 0.96 | +0.00 | 70.79 | +0.00 |
| Binary | `E2` | 71.82 ± 0.78 | -0.42 | 71.05 | +0.25 |
| Binary | `E3` | 72.33 ± 0.90 | +0.09 | 70.97 | +0.17 |
| Binary | `E4` | 72.17 ± 1.24 | -0.07 | 71.02 | +0.23 |
| Agency12 | `E1` | 84.75 ± 1.05 | +0.00 | 85.98 | +0.00 |
| Agency12 | `E2` | 84.60 ± 1.21 | -0.15 | 84.76 | -1.22 |
| Agency12 | `E3` | 84.37 ± 1.18 | -0.38 | 85.07 | -0.92 |
| Agency12 | `E4` | 84.29 ± 0.80 | -0.47 | 85.74 | -0.24 |

### Attention оношилгоо ба температурын мэдрэмж

Normalized entropy нь `1.0` байвал бүх токенд жигд жин оноож байгааг, бага байх тусам цөөн токенд төвлөрснийг илэрхийлнэ.

| Даалгавар | Загвар | CV Энтропи | Holdout Энтропи | Uniform (`τ → ∞`) үеийн CV Δ (pp) |
| --- | --- | ---: | ---: | ---: |
| Binary | `E1` | 1.0000 | 1.0000 | — |
| Binary | `E2` | 0.7364 | 0.7581 | -6.20 |
| Binary | `E3` | 0.9995 | 0.9994 | +0.01 |
| Binary | `E4` | 0.9579 | 0.9994 | -0.87 |
| Agency12 | `E1` | 1.0000 | 1.0000 | — |
| Agency12 | `E2` | 0.4645 | 0.5886 | -6.92 |
| Agency12 | `E3` | 0.9894 | 0.9913 | -0.27 |
| Agency12 | `E4` | 0.4892 | 0.4979 | -14.37 |

### Урт бичвэр (LongText, 96 туршилт, `max_len=500`) ба Embedding сонголт

Binary даалгаварт урт бичвэрийн босгоор (`P50` ≥ 28, `P75` ≥ 42, `P90` ≥ 67, `P95` ≥ 97 үг) 5-fold CV үнэлэхэд `E2`–`E4`-ийн `E1`-ээс зөрөх ялгаа `P90` дээр `-2.67` ба `-4.69 pp` хүртэл буурсан, `P95` дээр зөвхөн `E3` (`+0.99 pp`) өссөн ч holdout дээр `-2.13 pp` байв.

Agency12 дээр дөрвөн embedding хувилбарыг харьцуулахад:

| Embedding | Тайлбар | Дундаж Macro-F1 (`E1`–`E4`) |
| --- | --- | ---: |
| `FT1` | Custom FastText Skip-gram (300d, `min_n=max_n=5`) | **85.41%** |
| `FT2` | Custom FastText хувилбар 2 | 85.33% |
| `W2V` | Custom Word2Vec (subword n-gram-гүй) | 83.49% |
| `FT3` | Урьдчилан сургасан FastText | 80.33% |

## Өгөгдөл бэлтгэх, сургах, үнэлэх

Эх өгөгдөл нь [Kaggle 11-11.mn Dataset](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset) бөгөөд [data/raw/1111_dataset.csv](data/raw/1111_dataset.csv) замд байрлана. [config/preprocessing.toml](config/preprocessing.toml) тохиргооны дагуу эвдэрсэн кодчилол сэргээж, HTML/URL арилган, кирилл бичвэр (`min_text_len=5`, `2–500` үг) шүүж хоёр даалгаварт хуваана:

- **Binary (20,000 мөр):** `Negative` (*Гомдол*, *Шүүмжлэл*) ба `Neutral` (*Санал хүсэлт*, *Өргөдөл*); *Талархал* хасагдана. Holdout: `14,000 train / 2,000 val / 4,000 test`.
- **Agency12 (13,306 мөр):** 12 төрийн байгууллага (`10,645` development, `2,661` fixed test; 5-fold CV хуваалт бүрд `7,452 train / 1,064 val / 2,129 test`).

FastText embedding нь өгөгдөл алдагдахаас сэргийлж split бүрийн зөвхөн train корпус дээр тусдаа сургагдана.

```bash
# 1. Өгөгдөл бэлтгэх ба SHA-256 баталгаажуулах
bash scripts/prepare.sh --task all

# 2. Сургалт ба үнэлгээ (Binary Holdout болон Agency12 5-fold CV)
bash scripts/train.sh --task binary --protocol holdout --model all --device auto
bash scripts/evaluate.sh --task binary --protocol holdout --model all --device auto

bash scripts/train.sh --task agency12 --protocol cv --model all --device auto
bash scripts/evaluate.sh --task agency12 --protocol cv --model all --device auto

# 3. Шинэ текст дээр таамаглал хийх
bash scripts/predict.sh --text "Эмнэлгийн үйлчилгээ удаашралтай байна." --task binary --model e4

# 4. Тайлан болон LongText CLI
python3 main.py report --task all --protocol holdout
python3 main.py longtext --help
```

Сургалт, үнэлгээ, таамаглалын гаралт `artifacts/`, `outputs/`, `logs/` хавтаснуудад огноо-дугаараар (`YYYY-MM/DD/NNN`) хадгалагдана. Дэлгэрэнгүй шинжилгээг [судалгааны өгүүлэл (PDF)](docs/paper/Fasttext-on-1111.mn.pdf) болон [илтгэлээс](docs/ppt/Fasttext-on-1111.mn.pptx) үзнэ үү.

## Эх сурвалж

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017) — *Enriching Word Vectors with Subword Information*, TACL (FastText)
- Yang, Z., Yang, D., Dyer, C., He, X., Smola, A., & Hovy, E. (2016) — *Hierarchical Attention Networks for Document Classification*, NAACL-HLT
- Shen, T., Zhou, T., Long, G., Jiang, J., Pan, S., & Zhang, C. (2018) — *DiSAN: Directional Self-Attention Network for RNN/RNN-Free Language Understanding*, AAAI
- Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019) — *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, ICML
- Adhikari, A., Ram, A., Tang, R., & Lin, J. (2019) — *Rethinking Complex Neural Network Architectures for Document Classification*, NAACL-HLT
- Galassi, A., Lippi, M., & Torroni, P. (2020) — *Attention in Natural Language Processing*, IEEE TNNLS
- [Kaggle 11-11.mn Dataset](https://www.kaggle.com/datasets/enqush/mongolian-government-agency-1111mn-dataset)
