"""Compare the TeX draft with independently rebuilt tables; never edit the draft."""

import re

from src.analysis.paper_audit.render_results import MODELS, article_rq2
from src.utils.io import write_bytes


def verify(ev, data, main, longtext, attn):
    path = ev.paper / "Attention_Pooling_MUST_Draft.tex"
    ev.register(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    findings = []

    def add(status, line, topic, result):
        findings.append((status, line, topic, result))

    def locate(text):
        return next((i for i, line in enumerate(lines, 1) if text in line), None)

    def block(label):
        first = locate(r"\label{" + label + "}")
        if first is None:
            return []
        stop = next((i for i in range(first, len(lines)) if r"\bottomrule" in lines[i]), first)
        return list(enumerate(lines[first:stop], first + 1))

    def compare_rows(label, values, digits):
        section = block(label)
        for name, actual in values.items():
            choice = next(((line, text) for line, text in section if text.lstrip().startswith(name + " &")), None)
            evidence = [round(float(number), digits) for number in actual]
            if choice is None:
                add("НӨХӨХ", locate(r"\label{" + label + "}") or "-", f"{label} / {name}", f"Хүснэгтийн мөр алга. Дахин тооцсон {evidence}.")
                continue
            line, text = choice
            recorded = [float(value.replace(",", "")) for value in re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", text.split("&", 1)[1])]
            add("ТААРСАН" if recorded == evidence else "ЗӨРҮҮ", line, f"{label} / {name}",
                f"Ноорог {recorded}; дахин тооцсон {evidence}.")

    overview = data["overview"].set_index("task")
    compare_rows("tab:data", {name: overview.loc[["binary", "agency12"], key].tolist()
                 for name, key in (("Ангиллын тоо", "classes"), ("Нийт бичвэр", "total"),
                                   ("Хөгжүүлэлт", "development"), ("Тогтсон тест", "fixed_test"))}, 0)

    source = data["preprocessing"].query("task == 'binary'").set_index("stage")["rows"]
    initial = locate("мэдээллийн эх олонлогт")
    years = "--".join(str(value) for value in data["year_range"])
    raw_matches = bool(initial and years in lines[initial - 1] and f"{source['raw_rows']:,}" in lines[initial - 1])
    add("ТААРСАН" if raw_matches else "ЗӨРҮҮ", initial or "-", "Эх CSV-ийн мөр, он",
        f"Raw мөр {source['raw_rows']:,}; огнооноос танигдсан хүрээ {years}; танигдаагүй он {data['unparsed_years']}; "
        f"unique raw {source['raw_unique']:,}; clean corpus {source['after_normalized_dedup']:,}.")

    cfg = ev.config
    ft, bi = cfg["fasttext"], cfg["bilstm"]
    compare_rows("tab:params", {
        "Вектор / window": [ft["vector_size"], ft["window"]],
        "Negative samples / min count": [ft["negative"], ft["min_count"]],
        "Character n-gram / epoch": [ft["min_n"], ft["epochs"]],
        "BiLSTM hidden sizes": bi["hidden_sizes"],
        "Dense / max length": [bi["dense_dim"], bi["max_len"]],
        "Spatial / inter-layer dropout": [bi["spatial_dropout"], bi["inter_layer_dropout"]],
        "Classifier / attention dropout": [bi["dropout"], cfg["attention"]["dropout"]],
        "Optimizer / learning rate": [bi["lr"]],
        "Batch size / max epoch": [bi["batch_size"], bi["epochs"]],
        "Patience / gradient clipping": [bi["patience"], bi["grad_clip_norm"]],
    }, 6)
    fast_line = locate("FastText & Skip-gram")
    add("ТААРСАН" if ft["sg"] == 1 and fast_line else "ЗӨРҮҮ", fast_line or "-", "FastText алгоритм",
        f"sg={ft['sg']}; тэмдэгтийн n-gram min_n={ft['min_n']}, max_n={ft['max_n']}; frozen={bi['freeze_embedding']}.")

    cv = main["cv"].set_index(["task", "model"])
    fixed = main["holdout"].set_index(["task", "model"])
    main_values = {}
    for model in MODELS:
        values = []
        for task in ("binary", "agency12"):
            values.extend([100 * cv.loc[(task, model), "macro_f1_mean"], 100 * cv.loc[(task, model), "macro_f1_sample_sd"],
                           100 * fixed.loc[(task, model), "macro_f1"]])
        main_values[model] = values
    compare_rows("tab:main", main_values, 2)
    long = article_rq2(longtext).set_index("percentile")
    compare_rows("tab:long", {key: row.tolist() for key, row in long.iterrows()}, 2)

    count_text = locate("нийт 128 загвар")
    counts = main["scores"]["protocol"].value_counts()
    add("ТААРСАН" if count_text and (counts["cv"], counts["holdout"]) == (120, 8) else "ЗӨРҮҮ",
        count_text or "-", "Үндсэн job-ийн тоо", f"CV {counts['cv']}; fixed holdout {counts['holdout']}.")
    n = longtext["jobs"]["protocol"].value_counts()
    count_text = locate("нийт 96 сургалт")
    add("ТААРСАН" if count_text and (n["cv"], n["holdout"]) == (80, 16) else "ЗӨРҮҮ",
        count_text or "-", "LongText job-ийн тоо", f"CV {n['cv']}; fixed holdout {n['holdout']}.")

    rq1 = main["stats"]["cv_corrected_tests.csv"]
    value = rq1.query("task == 'binary' and model == 'E3'")["mean_macro_f1_difference_pp"].item()
    line = locate("CV дундаж E1-ээс")
    match = bool(line and f"{value:.2f} нэгж" in lines[line - 1])
    add("ТААРСАН" if match else "ЗӨРҮҮ", line or "-", "RQ1 / Binary E3–E1 CV зөрүү", f"{value:+.6f} pp.")
    min_p = rq1["p_holm"].min()
    add("ТААРСАН" if min_p >= 0.05 else "ЗӨРҮҮ", locate("Holm засварыг хэрэглэхэд") or "-", "RQ1 / CV статистик дүгнэлт",
        f"Task тус бүрт Holm хэрэглэсний дараах хамгийн бага p={min_p:.6f}. Bootstrap CI нь Macro-F1-д, McNemar p нь "
        "ангиллын зөв/буруу хосод хамаарна. Тоонууд тусдаа хүснэгтэд байна.")

    ent = attn["entropy"].query("protocol == 'cv' and model == 'E3'").set_index("task")["mean"]
    line = locate("E3 загварын CV энтропийн")
    matches = bool(line and all(f"{v:.5f}" in lines[line - 1] for v in ent))
    add("ТААРСАН" if matches else "ЗӨРҮҮ", line or "-", "RQ3 / E3 normalized entropy",
        "; ".join(f"{task} {val:.8f}" for task, val in ent.items()))
    plain = attn["temp_cv"].query("condition == 'uniform'").set_index(["task", "model"])["delta_vs_tau1_pp_mean"]
    line = locate("Долоон temperature")
    compare = [abs(plain.loc[("binary", "E2")]), abs(plain.loc[("agency12", "E4")])]
    matches = bool(line and all(f"{v:.2f} нэгж" in lines[line - 1] for v in compare))
    add("ТААРСАН" if matches else "ЗӨРҮҮ", line or "-", "RQ3 / uniform нөхцөлийн зөрүү",
        f"Эдгээр нь CV fold mean: Binary E2 {plain.loc[('binary', 'E2')]:+.6f} pp, "
        f"Binary E3 {plain.loc[('binary', 'E3')]:+.6f} pp, Agency12 E4 {plain.loc[('agency12', 'E4')]:+.6f} pp.")
    add("ТОДРУУЛАХ", line or "-", "RQ3 / протоколын нэр",
        "Uniform зөрүүний өмнөх өгүүлбэрт CV-ийн дундаж гэдгийг тодруул. Fixed holdout-ыг тусад нь тайлагнасан.")
    cosine = attn["head_pairs"].groupby(["task", "protocol"])["cosine_similarity_mean"].mean()
    add("НӨХӨХ", locate("толгой хоорондын cosine") or "-", "RQ3 / E4 head similarity",
        "; ".join(f"{task} {proto} {value:.6f}" for (task, proto), value in cosine.items()) + ". "
        "Зургаан head pair-ийн дундаж. Өндөр төстэй байдал нь redundancy-ийн баталгаа болохгүй.")
    add("ТОДРУУЛАХ", locate(r"z=\operatorname{Concat}") or "-", "E4 / output projection bias",
        "PyTorch E4 нь learned projection bias-тай. Томьёонд bias-ийг орхисон бол хялбаршуулсан тэмдэглэгээ гэж тодруулах.")
    add("ТОДРУУЛАХ", locate("Хөгжүүлэлтийн олонлогт 42") or "-", "Train / validation / test",
        "Main split-ийн бодит дэмжлэг main_split_support.csv-д байна. CV-д validation хэмжээг development-ийн "
        "ойролцоогоор 10%-аар тогтоож, fold test-ийг хассан хэсгээс сонгосон. Holdout training-ийн validation нь development-ийн 12.5%.")
    add("ТОДРУУЛАХ", locate("Нийтлэг outer holdout") or "-", "RQ2 / holdout ба өмнөх cohort",
        "LongText-ийн нэг outer holdout нь бүх босгод хамгаалагдсан. Өмнөх Research cohort-той overlap байж болно; "
        "өмнөх судалгаанаас хараат бус validation гэж үзэхгүй. Тэнцвэржүүлсэн cohort заавал бүрэн nested биш.")

    for n, line in enumerate(lines, 1):
        if n > locate(r"\begin{document}") and r"\todo{" in line:
            for text in re.findall(r"\\todo\{([^{}]*)\}", line):
                add("НӨХӨХ", n, "Ноорогт үлдсэн тэмдэглэл", text)
        elif line.lstrip().startswith("%") and "TODO:" in line:
            add("НӨХӨХ", n, "Ноорогт үлдсэн тэмдэглэл", line.split("TODO:", 1)[1].strip())
        for fig in re.findall(r"\\figslot\{(figures/[^{}]+)\}", line):
            pdf = ev.paper / fig
            png = pdf.with_suffix(".png")
            ok = pdf.is_file() and png.is_file() and pdf.read_bytes().startswith(b"%PDF")
            add("ТААРСАН" if ok else "НӨХӨХ", n, "Зургийн зам", f"[{fig}]({fig}), PNG хувилбар.")
    section_count = sum(line.startswith(r"\section{") for line in lines)
    add("ТААРСАН" if section_count == 5 else "ЗӨРҮҮ", "-", "Үндсэн бүлгийн тоо", f"{section_count}. TeX эхийг өөрчлөөгүй.")

    report = [
        "# Өгүүллийн баталгаажуулалтын тайлан", "",
        "128 үндсэн болон 96 LongText үнэлгээг хадгалсан prediction-оос нэгтгэж, урьдчилсан боловсруулалт, split, "
        "параметр, өмнөх attention тайлангийн fingerprint-ийг тулгав. Эшлэлийн ном зүй болон загварын анхны "
        "initialization энэ тоон шалгалтын хүрээнд дахин баталгаажаагүй.", "",
        "| Төлөв | TeX мөр | Шалгасан зүйл | Үр дүн |", "|---|---:|---|---|",
    ]
    for status, line, topic, result in findings:
        report.append(f"| {status} | {line} | {topic.replace('|', '&#124;')} | {result.replace('|', '&#124;')} |")
    counts = {status: sum(record[0] == status for record in findings)
              for status in ("ТААРСАН", "ЗӨРҮҮ", "ТОДРУУЛАХ", "НӨХӨХ")}
    report.extend(["", "Нийт " + ", ".join(f"{key} {value}" for key, value in counts.items()) + ".", "",
                   "Унших эх файлын SHA-256 жагсаалт [source_manifest.json](source_manifest.json)-д байна.",
                   "TeX-ийг хөрвүүлж шалгаагүй. Зургийн файл бүрийг PDF magic byte болон PNG файл байгаа эсэхээр тулгасан.", ""])
    write_bytes(ev.paper / "verification_report.md", "\n".join(report).encode("utf-8"))
    return counts, findings
