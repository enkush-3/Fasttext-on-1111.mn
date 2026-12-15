"""Rebuild the certified Binary and Agency12 cohorts from the approved raw CSV."""

from hashlib import sha256
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.preprocessing.dataset import (check_approved_snapshot, check_split_integrity, load_manifest, sample_class_year,
                              split_class_year, text_hash)
from src.preprocessing.text import (URL_RE, _normalize_mongolian, _strip_markup, binary_labels, clean_label, detect_script,
                           feedback_year, read_csv_safely, repair_encoding)
from src.utils.io import COLUMNS, IDENTITY, TEXT, csv, file_sha256, fingerprint, job_lock, write_json

LOGGER = logging.getLogger(__name__)

BINARY_LABELS = ("Negative", "Neutral")
TYPE_SETTINGS = {"exclude_labels": ["Талархал"],
                 "label_map": {"Санал хүсэлт": "Neutral", "Өргөдөл": "Neutral", "Шүүмжлэл": "Negative", "Гомдол": "Negative"}}
AGENCIES = (
    "Улсын бүртгэлийн ерөнхий газар", "Цагдаагийн ерөнхий газар", "Сангийн яам", "Татварын ерөнхий газар",
    "Нийгмийн даатгалын ерөнхий газар", "Зам, тээврийн хөгжлийн яам", "Мэргэжлийн хяналтын ерөнхий газар",
    "Харилцаа холбооны зохицуулах хороо", "Эрчим хүчний яам", "Шударга өрсөлдөөн, хэрэглэгчийн төлөө газар",
    "Хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам", "Хууль зүй, дотоод хэргийн яам",
)
AGENCY_REFERENCE = "dd5b805c0f396880887f2e6435f5c1c8a2b0c12889408e966b6a476ba72fd5de"
AGENCY_DEVELOPMENT = "cd65384b155deee7fca9bd55e1029b5e9087f4db087a23bbf6361b946b49e191"
AGENCY_TEST = "6111afa307c2c74c0bc0ecaee254ec2b43c8417d4e696586ad7a064dcaa97420"


def _legacy_sha(frame):
    # The approved Windows CSV seals use CRLF regardless of the host rebuilding them.
    return sha256(frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8")).hexdigest()


def _text(value):
    if not value.strip():
        return None
    text, discarded, _ = repair_encoding(value, max_unrecoverable_ratio=0.03)
    text = URL_RE.sub(" ", _strip_markup(text))
    if discarded or detect_script(text) != "cyrillic":
        return None
    normalized = _normalize_mongolian(text)
    return normalized if len(normalized) >= 5 and 2 <= len(normalized.split()) <= 500 else None


def clean_text(value: str) -> str:
    """Clean one Mongolian text input using the verified preprocessing rules."""
    cleaned = _text(str(value or ""))
    return cleaned if cleaned is not None else ""


def _clean_representatives(raw, target, classify):
    data = raw[["content", target, "created_at"]].copy()
    data[target] = data[target].map(clean_label)
    data["row_id"] = data.index + 1
    data["year"] = feedback_year(data["created_at"])
    labels, evidence = classify(data[target])
    data["label_name"] = labels
    groups = data.assign(_evidence=evidence).groupby("content", sort=False)
    tags = {content: frozenset(tag for tag in values if tag) for content, values in groups["_evidence"]}
    order = labels.notna().sort_values(ascending=False, kind="stable").index
    unique = data.loc[order].drop_duplicates("content").sort_index().copy()
    raw_unique = len(unique)
    unique["clean_content"] = unique["content"].map(_text)
    clean = unique.dropna(subset=["clean_content"]).copy()
    clean["text_hash"] = clean["clean_content"].map(text_hash)
    clean["_evidence"] = clean["content"].map(tags)
    return clean, raw_unique


def _publish(folder, task, development, test, *, labels, raw_sha, audit, corpus=None):
    development, test = development[COLUMNS], test[COLUMNS]
    check_split_integrity({"development": development, "test": test})
    with TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        tables = {"development": development, "test": test, "test_ids": test[IDENTITY]}
        if corpus is not None:
            check_split_integrity({"clean_corpus": corpus})
            tables["corpus"] = corpus[TEXT]
        for name, frame in tables.items():
            csv(stage / f"{name}.csv", frame)
        counts = {name: frame["label_name"].value_counts().sort_index().to_dict()
                  for name, frame in (("development", development), ("test", test))}
        manifest = {"protocol": "research_dataset_v1", "task": task, "raw_sha256": raw_sha,
                    "labels": labels, "rows": {"development": len(development), "test": len(test)},
                    "class_counts": counts, "preprocessing": audit,
                    "test_class_year": test.groupby(["label_name", "year"]).size().rename("rows").reset_index().to_dict("records"),
                    "files": {name: file_sha256(stage / f"{name}.csv") for name in tables}}
        manifest["dataset_sha256"] = fingerprint(manifest)
        check_approved_snapshot(manifest)
        write_json(stage / "manifest.json", manifest)
        stage.rename(folder)
    return manifest


def _binary(folder, raw, raw_sha, settings):
    def classify(values):
        labels = binary_labels(values, TYPE_SETTINGS)
        return labels, labels.fillna("")

    clean, raw_unique = _clean_representatives(raw, "type_text", classify)
    flags = clean.groupby("text_hash")["_evidence"].agg(lambda groups: frozenset().union(*groups))
    conflicts = flags.index[flags.map(len).gt(1)]
    clean = clean.loc[~clean["text_hash"].isin(conflicts)]
    selected = clean["label_name"].notna()
    priority = selected.sort_values(ascending=False, kind="stable").index
    ids = clean.loc[priority].drop_duplicates("text_hash").index
    corpus = clean.loc[clean.index.isin(ids), TEXT]
    sampled = sample_class_year(clean.loc[clean.index.isin(ids) & selected, :], "label_name", 10000, 42)
    sampled["label"] = sampled["label_name"].map(dict(zip(BINARY_LABELS, range(2))))
    split = split_class_year(sampled, "label_name", 0.10, 0.20, 42)
    train, validation, test = (split[k] for k in ("train", "val", "test"))
    identity_sha = fingerprint(sampled[IDENTITY].astype(str).sort_values("row_id").to_dict("records"))
    legacy_test = test[[*TEXT, "created_at", "year", "label_name", "label"]].rename(columns={"label_name": "type_text"})
    base = corpus.loc[~corpus["text_hash"].isin(pd.concat([validation, test])["text_hash"])]
    full = pd.concat([base, validation[TEXT], test[TEXT]], ignore_index=True)
    if (len(sampled) != 20000 or len(full) != 71671 or identity_sha != settings["binary_sample_sha256"]
            or _legacy_sha(legacy_test) != settings["binary_test_sha256"] or _legacy_sha(base) != settings["binary_corpus_sha256"]):
        raise ValueError("Binary sample, fixed test or full corpus differs from the approved fingerprints")
    audit = {"raw_rows": len(raw), "raw_unique": raw_unique, "clean_corpus_rows": len(full),
             "conflict_groups_removed": len(conflicts), "sample_sha256": identity_sha,
             "fixed_test_sha256": settings["binary_test_sha256"]}
    return _publish(folder, "binary", pd.concat([train, validation]), test, labels=list(BINARY_LABELS),
                    raw_sha=raw_sha, audit=audit, corpus=full)


def _agency(folder, raw, raw_sha, settings):
    clean, raw_unique = _clean_representatives(raw, "agency", lambda values: (values.where(values.isin(AGENCIES)), values))
    flags = clean.groupby("text_hash", sort=False)["_evidence"].agg(lambda groups: frozenset().union(*groups))
    conflicts = flags.index[flags.map(lambda labels: len(labels) > 1 and not labels.isdisjoint(AGENCIES))]
    eligible = clean.loc[clean["label_name"].notna() & ~clean["text_hash"].isin(conflicts)].drop_duplicates("text_hash").copy()
    eligible["label"] = eligible["label_name"].map(dict(zip(AGENCIES, range(len(AGENCIES)))))
    split = split_class_year(eligible, "label_name", 0.20, 0.0, 42)
    development, test = split["train"], split["val"]
    legacy = [*TEXT, "created_at", "year", "agency", "label"]
    if (len(eligible) != 13306 or tuple(sorted(eligible["label_name"].unique())) != tuple(sorted(AGENCIES))
            or settings["agency12_dataset_sha256"] != AGENCY_REFERENCE
            or _legacy_sha(development[legacy]) != AGENCY_DEVELOPMENT or _legacy_sha(test[legacy]) != AGENCY_TEST):
        raise ValueError("Agency12 cohort, label mapping or fixed pool differs from the approved fingerprints")
    audit = {"raw_rows": len(raw), "raw_unique": raw_unique, "eligible_rows": len(eligible),
             "conflict_groups_removed": len(conflicts), "reference_sha256": AGENCY_REFERENCE, "fixed_test_sha256": AGENCY_TEST}
    return _publish(folder, "agency12", development, test.sort_values("row_id"), labels=list(AGENCIES), raw_sha=raw_sha, audit=audit)


def prepare(cfg, task, base):
    LOGGER.info("Өгөгдөл бэлтгэж эхэллээ. Task=%s", task)
    raw = Path(cfg["paths"]["raw_csv"])
    raw_sha = file_sha256(raw)
    if raw_sha != cfg["dataset"]["raw_sha256"]:
        raise ValueError("Raw CSV fingerprint differs from the approved research source")
    base.mkdir(parents=True, exist_ok=True)
    with job_lock(base / ".prepare.lock", wait_seconds=60):
        binary, folder = base / "binary", base / task
        if not binary.exists() or not folder.exists():
            frame, _ = read_csv_safely(raw)
            LOGGER.info("Эх CSV-г уншлаа. Нийт мөр=%d", len(frame))
            if not binary.exists():
                source = _binary(binary, frame, raw_sha, cfg["dataset"])
                LOGGER.info("Цэвэр суурь корпусыг бэлтгэлээ. Мөр=%d", source["preprocessing"]["clean_corpus_rows"])
            if task == "agency12" and not folder.exists():
                _agency(folder, frame, raw_sha, cfg["dataset"])
        else:
            LOGGER.info("Бэлтгэсэн өгөгдлийг дахин ашиглаж байна. Task=%s", task)
        manifest = load_manifest(folder)
        for name, digest in manifest["files"].items():
            if file_sha256(folder / f"{name}.csv") != digest:
                raise ValueError(f"Prepared dataset fingerprint mismatch: {folder / name}")
        if manifest["task"] != task or manifest["raw_sha256"] != raw_sha:
            raise ValueError(f"Prepared dataset identity mismatch: {folder}")
        audit, rows = manifest["preprocessing"], manifest["rows"]
        LOGGER.info("Өгөгдөл бэлтгэж дууслаа. Task=%s, эх мөр=%s, давхардалгүй эх мөр=%s, "
                    "development=%d, fixed test=%d, ангилал=%d", task, audit.get("raw_rows", "тодорхойгүй"),
                    audit.get("raw_unique", "тодорхойгүй"), rows["development"], rows["test"], len(manifest["labels"]))
        return manifest
