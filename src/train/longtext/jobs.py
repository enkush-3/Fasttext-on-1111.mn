"""Independent LongText training jobs and gated test evaluation."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from src.train.longtext import data
from src.models import fasttext_builder as ft
from src.preprocessing import dataset
from src.train import evaluation, trainer
from src.train.experiment import TEST_FILES, TRAIN_FILES, _completed, _digests
from src.utils.io import IDENTITY, MODELS, file_sha256, fingerprint, job_lock, read_json, select_device, write_json

LOGGER = logging.getLogger("research.longtext.jobs")
TASK = "binary-longtext"


def selection(manifest, percentile="all", protocol="all", fold=None):
    keys = [key for key in manifest["positions"]
            if (percentile == "all" or key.split("/")[0] == percentile)
            and (protocol == "all" or key.split("/")[1].split("-")[0] == protocol)
            and (fold is None or key.endswith(f"/cv-{fold}"))]
    return keys


def identity_for(manifest, key):
    percentile, position = key.split("/")
    cv = position.startswith("cv-")
    cutoff = manifest["percentiles"][percentile]["cutoff"]
    record = manifest["positions"][key]
    partition = {"manifest_file_sha256": record["sha256"], "cutoff": cutoff, "position": key,
                 "outer_partition_sha256": manifest["files"]["population.csv"],
                 "common_cv_test_sha256": manifest["files"]["cv_test_ids.csv"]}
    return {"dataset_sha256": manifest["dataset_sha256"], "task": TASK, "protocol": "cv" if cv else "holdout",
            "percentile": percentile, "cutoff": cutoff, "seed": data.SEED, "fold": int(position[3:]) if cv else None,
            "split_sha256": fingerprint(partition), "partition_sha256": partition,
            "corpus_sha256": record["corpus_sha256"], "rows": record["rows"]}


def embedding_spec(settings, manifest, key):
    split = dataset.Split(identity_for(manifest, key), None, None, None, None, manifest["labels"])
    return ft.specification(split, settings["fasttext"], source=manifest["source_sha256"])


def embedding_path(output, spec):
    return output / "embeddings" / spec["task"] / spec["protocol"] / fingerprint(spec)[:16]


def run_path(output, key, model):
    return output / "runs" / key / model


def job_identity(manifest, key, model, spec, embedding_sha, vocab_size):
    identity = {**identity_for(manifest, key), "config_sha256": manifest["config_sha256"],
                "source_sha256": manifest["source_sha256"], "cache_sha256": fingerprint(spec),
                "embedding_sha256": embedding_sha, "vocab_size": vocab_size, "model": model}
    identity["job_sha256"] = fingerprint(identity)
    return identity


def inspect_runs(output, settings, manifest, key, models=MODELS):
    """Verify existing checksummed run artifacts without opening test text or mmap arrays."""
    present = {model: run_path(output, key, model) for model in models if run_path(output, key, model).exists()}
    if not present:
        return {}
    spec = embedding_spec(settings, manifest, key)
    cache = embedding_path(output, spec)
    seal = read_json(cache / "manifest.json")
    if (seal["spec"] != spec or seal["spec_sha256"] != fingerprint(spec) or set(seal["files"]) != set(ft.FILES)
            or not all((cache / name).is_file() for name in ft.FILES)
            or seal["files"]["vocab.json"] != file_sha256(cache / "vocab.json")):
        raise ValueError(f"LongText FastText cache fingerprint mismatch: {cache}")
    vocab_size = len(read_json(cache / "vocab.json"))
    return {model: _completed(path, job_identity(manifest, key, model, spec, seal["embedding_sha256"], vocab_size))
            for model, path in present.items()}


def planning_summary(manifest, positions, keys, models, *, cached=()):
    rows = [{"position": key, **positions[key], "models": [model.upper() for model in models],
             "cached_embedding": key in cached} for key in keys]
    cv = sum("/cv-" in key for key in keys) * len(models)
    holdout = len(rows) * len(models) - cv
    return {"planned_cv_neural_jobs": cv, "planned_final_neural_jobs": holdout, "planned_neural_jobs": cv + holdout,
            "planned_fasttext_fits": len(rows), "fasttext_fits_needed": len(rows) - len(cached), "plan": rows,
            "data_audit": {k: manifest[k] for k in ("rows", "classes", "percentiles", "provenance", "prior_overlap",
                                                   "historical_coverage", "historically_independent")}}


def _materialize(roles, corpus):
    merged = roles.merge(corpus, on=IDENTITY, how="left", sort=False, validate="one_to_one")
    if merged["clean_content"].isna().any():
        raise ValueError("LongText split row IDs or normalized text hashes do not match the corpus")
    if not merged["clean_content"].str.split().str.len().eq(merged["words"].astype(int)).all():
        raise ValueError("LongText split length mismatch")
    return merged


def make_split(folder, manifest, key, population, common_tests, base, *, include_test=False, outer_text=None):
    roles = data.read_roles(folder, manifest, key)
    record = manifest["positions"][key]
    identity = identity_for(manifest, key)
    encoded_fold = str(identity["fold"]) if identity["fold"] is not None else ""
    markers = {"percentile": identity["percentile"], "protocol": identity["protocol"],
               "fold": encoded_fold, "seed": str(identity["seed"])}
    if any(not roles[column].eq(value).all() for column, value in markers.items()):
        raise ValueError("LongText manifest is for a different percentile, protocol, fold or seed")
    parts = {role: roles.loc[roles["role"].eq(role)] for role in ("train", "val", "test")}
    if (len(roles) != sum(map(len, parts.values())) or any(len(part) != record["rows"][role] for role, part in parts.items())
            or any(roles[column].duplicated().any() or roles[column].eq("").any() for column in IDENTITY)):
        raise ValueError("LongText split role, size or identity mismatch")
    label_map = dict(zip(("0", "1"), manifest["labels"]))
    for name, part in parts.items():
        if (set(part["label"]) != set(label_map) or not part["label"].map(label_map).eq(part["label_name"]).all()
                or not part["words"].astype(int).ge(manifest["percentiles"][key.split("/")[0]]["cutoff"]).all()):
            raise ValueError(f"LongText label mapping, class support or cutoff mismatch: {key}/{name}")
    train, val = (_materialize(parts[role], base) for role in ("train", "val"))
    excluded = data.held_identities(population, common_tests, key, parts["test"])
    corpus, audit = dataset.build_corpus(base, train, val, excluded)
    if len(corpus) != record["corpus_rows"] or data.corpus_fingerprint(corpus) != identity["corpus_sha256"]:
        raise ValueError(f"LongText permitted corpus fingerprint mismatch: {key}")
    corpus = corpus.sort_values("row_id", kind="stable")
    audit["outer_overlap"] = dataset._overlap(dataset._identity_sets(corpus, "LongText corpus"),
                                              {k: set(population.loc[population["outer_role"].eq("holdout"), k])
                                               for k in IDENTITY})
    if any(audit["outer_overlap"].values()):
        raise ValueError("LongText corpus overlaps the common outer holdout")
    audit["test_overlap"] = {column: int(corpus[column].isin(parts["test"][column]).sum()) for column in IDENTITY}
    if any(audit["test_overlap"].values()):
        raise ValueError("LongText corpus overlaps this split's test")
    test = None
    if include_test:
        source = base if identity["protocol"] == "cv" else outer_text
        if source is None:
            raise ValueError("Outer test must be opened by explicit, gated evaluation")
        test = _materialize(parts["test"], source)
        dataset.check_split_integrity({"train": train, "val": val, "test": test})
    identity["corpus_audit"] = audit
    return dataset.Split(identity, train, val, test, corpus, manifest["labels"])


def _require_trained(output, settings, manifest, keys, models):
    for key in keys:
        found = inspect_runs(output, settings, manifest, key, models)
        if set(found) != set(models):
            missing = ", ".join(model.upper() for model in models if model not in found)
            raise RuntimeError(f"Сургалт дутуу байна: {key}, model={missing}")


def execute(output, settings, manifest, keys, models, *, action, device_name="auto"):
    if action not in {"train", "evaluate"} or not keys:
        raise ValueError("Ажиллуулах боломжтой LongText split сонгогдоогүй.")
    device = select_device({"training": {"device": device_name}})
    folder = output / "data"
    evaluating = action == "evaluate"
    final = evaluating and any("/holdout" in key for key in keys)
    if final:
        # No outer-test text access until every runnable CV and final job is sealed.
        _require_trained(output, settings, manifest, manifest["positions"], MODELS)
    elif evaluating:
        _require_trained(output, settings, manifest, keys, models)
    population = data.read_table(folder, manifest, "population.csv")
    common_tests = data.read_table(folder, manifest, "cv_test_ids.csv")
    base = data.read_table(folder, manifest, "development_corpus.csv")
    outer_text = data.read_table(folder, manifest, "outer_text.csv") if final else None
    totals = {"planned": len(keys) * len(models), "trained": 0, "evaluated": 0, "skipped_completed": 0}
    done = 0
    for key in keys:
        split = make_split(folder, manifest, key, population, common_tests, base,
                           include_test=evaluating, outer_text=outer_text)
        spec = embedding_spec(settings, manifest, key)
        # A retained checkpoint without its exact frozen cache must not trigger a refit.
        if not embedding_path(output, spec).is_dir() and any(run_path(output, key, model).exists() for model in MODELS):
            raise ValueError(f"Missing original cache for a completed LongText run: {key}")
        LOGGER.info("%s | Seed=%d, train=%d, val=%d, test=%d, FastText корпус=%d.",
                    key, data.SEED, len(split.train), len(split.validation), split.identity["rows"]["test"], len(split.corpus))
        cache = ft.prepare(output, split, spec, allow_fit=not evaluating)
        prepared = None
        for model in models:
            done += 1
            directory = run_path(output, key, model)
            identity = job_identity(manifest, key, model, spec, cache[-1]["embedding_sha256"], len(cache[0]))
            LOGGER.info("Job %d/%d | %s, model=%s, seed=%d.", done, totals["planned"], key, model.upper(), data.SEED)
            with job_lock(directory.parent / f".{model}.lock", wait_seconds=60):
                complete = _completed(directory, identity)
                if complete and (not evaluating or "test" in complete[1]):
                    totals["skipped_completed"] += 1
                    LOGGER.info("Дууссан ажлыг алгаслаа. %s, model=%s.", key, model.upper())
                    continue
                if evaluating:
                    if complete is None:
                        raise RuntimeError(f"Сургалт дутуу байна: {directory}")
                    scores = evaluation.evaluate(directory, split, settings, model, identity, cache, device)
                    write_json(directory / "metrics.json", {**complete[1], "test": scores, "test_sha256": fingerprint(scores),
                                                            "test_files": _digests(directory, TEST_FILES)})
                    totals["evaluated"] += 1
                    LOGGER.info("Үнэлгээ дууслаа. Macro-F1=%.6f, Accuracy=%.6f.", scores["macro_f1"], scores["accuracy"])
                else:
                    try:
                        if prepared is None:
                            prepared = ft.prepare_frames(split, settings, cache)
                        with TemporaryDirectory(dir=directory.parent) as temp:
                            stage = Path(temp) / model
                            stage.mkdir()
                            scores = trainer.train(stage, settings, model, split, identity, prepared, device)
                            write_json(stage / "metrics.json", {"validation": scores})
                            write_json(stage / "config.json",
                                       {"identity": identity, "settings": settings, "split": split.identity,
                                        "validation_sha256": fingerprint(scores), "files": _digests(stage, TRAIN_FILES)})
                            stage.rename(directory)
                    except torch.OutOfMemoryError as error:
                        raise RuntimeError(f"CUDA VRAM хүрэлцсэнгүй: {key}/{model.upper()}, "
                                           f"batch_size={settings['bilstm']['batch_size']}, "
                                           f"max_len={settings['bilstm']['max_len']}.") from error
                    totals["trained"] += 1
                    LOGGER.info("Шилдэг checkpoint хадгаллаа. %s", directory / "best_model.pt")
        del prepared, cache
    return totals
