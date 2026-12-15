"""A shared job plan, compact artifact verification and protocol-scoped reports."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from src.models import fasttext_builder as ft
from src.preprocessing import dataset
from src.train import evaluation, trainer
from src.utils.io import MODELS, file_sha256, fingerprint, job_lock, read_json, select_device, source_sha256, write_json

LOGGER = logging.getLogger(__name__)

TRAIN_FILES = ("best_model.pt", "history.csv")
TEST_FILES = ("predictions.csv", "class_metrics.csv", "confusion_matrix.csv")


def _digests(directory, names):
    return {name: file_sha256(directory / name) for name in names}


def _completed(directory, expected=None):
    if not directory.exists():
        return None
    config = read_json(directory / "config.json")
    metrics = read_json(directory / "metrics.json")
    identity = config["identity"]
    if (expected is not None and identity != expected or identity["job_sha256"] != fingerprint(
        {key: value for key, value in identity.items() if key != "job_sha256"}
    ) or identity["config_sha256"] != fingerprint(config["settings"])
            or identity["split_sha256"] != config["split"]["split_sha256"]
            or identity["dataset_sha256"] != config["split"]["dataset_sha256"]
            or identity["corpus_sha256"] != config["split"]["corpus_sha256"]
            or identity["split_sha256"] != fingerprint(config["split"]["partition_sha256"])
            or config["files"] != _digests(directory, TRAIN_FILES)
            or config["validation_sha256"] != fingerprint(metrics["validation"])):
        raise ValueError(f"Research training artifact fingerprint mismatch: {directory}")
    if "test" in metrics and (metrics.get("test_files") != _digests(directory, TEST_FILES)
                              or metrics.get("test_sha256", fingerprint(metrics["test"])) != fingerprint(metrics["test"])):
        raise ValueError(f"Research evaluation artifact fingerprint mismatch: {directory}")
    return config, metrics


def _selection(cfg, protocol, seeds, folds):
    size = cfg["protocol"]["folds"]
    if seeds is None:
        seeds = cfg["protocol"]["repeat_seeds"] if protocol == "repeated-holdout" else [cfg["protocol"]["seed"]]
    if folds is not None and protocol != "cv":
        raise ValueError("--fold is only valid with --protocol cv")
    if size != 5 or (folds is not None and any(fold not in range(1, size + 1) for fold in folds)):
        raise ValueError("CV uses five folds numbered 1 through 5")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be nonnegative 32-bit integers")
    return tuple(dict.fromkeys(seeds)), tuple(dict.fromkeys(folds or range(1, size + 1))) if protocol == "cv" else (None,)


def execute(
    cfg,
    output,
    *,
    action,
    tasks,
    models,
    protocol,
    seeds=None,
    folds=None,
    device_name="auto",
    dry_run=False,
    data_root=None,
    embeddings_root=None,
    runs_root=None,
):
    selected_seeds, selected_folds = _selection(cfg, protocol, seeds, folds)
    config = {key: cfg[key] for key in ("fasttext", "bilstm", "attention")}
    config_sha = fingerprint(config)
    source = source_sha256()
    device = None if dry_run else select_device({"training": {"device": device_name}})
    if not dry_run and action == "train" and min(config["bilstm"]["epochs"], config["bilstm"]["patience"]) < 1:
        raise ValueError("Epochs and patience must be positive")
    resolved_data = Path(data_root) if data_root is not None else (output / "data")
    resolved_embeddings = Path(embeddings_root) if embeddings_root is not None else (output / "embeddings")
    resolved_runs = Path(runs_root) if runs_root is not None else (output / "runs")
    total = len(tasks) * len(selected_seeds) * len(selected_folds) * len(models)
    label = "Сургалт" if action == "train" else "Үнэлгээ"
    LOGGER.info("%s нийт %d job төлөвлөсөн. Protocol=%s", label, total, protocol)
    planned, missing, trained, evaluated, skipped = [], 0, 0, 0, 0
    for task in tasks:
        LOGGER.info("Баталгаажсан өгөгдлийг уншиж байна. Task=%s", task)
        data = dataset.load(resolved_data, task, cfg,
                            read_test=action == "evaluate" and not dry_run and protocol == "holdout")
        for seed in selected_seeds:
            tests = dataset.cv_folds(data.development, seed, cfg["protocol"]["folds"]) if protocol == "cv" else None
            for fold in selected_folds:
                split = dataset.make_split(data, protocol, seed, fold=fold, tests=tests,
                                           include_test=action == "evaluate" and not dry_run)
                spec = ft.specification(split, config["fasttext"], source=source)
                spec_sha = fingerprint(spec)
                common = {key: split.identity[key] for key in ("dataset_sha256", "task", "protocol", "seed", "fold",
                                                                 "split_sha256", "corpus_sha256")}
                common.update(source_sha256=source, config_sha256=config_sha, cache_sha256=spec_sha)
                partition = resolved_runs / task / protocol / f"s{seed}" / f"f{fold or 0}" / fingerprint(common)[:16]
                cached = (resolved_embeddings / task / protocol / spec_sha[:16] / "manifest.json").is_file()
                if not cached and partition.is_dir() and any((partition / model).is_dir() for model in MODELS):
                    raise ValueError("A completed research job lost its FastText cache")
                planned.append({**split.identity, "models": list(models), "cached_embedding": cached,
                                "directory": str(partition)})
                missing += int(not cached)
                fold_label = fold if fold is not None else "-"
                rows = split.identity["rows"]
                LOGGER.info("Хуваалт бэлэн. Task=%s, seed=%d, fold=%s, train=%d, val=%d, test=%d, "
                            "FastText корпусын мөр=%d", task, seed, fold_label, rows["train"], rows["val"],
                            rows["test"], len(split.corpus))
                if dry_run:
                    LOGGER.info("FastText cache: %s. Төлөвлөсөн model: %s",
                                "байгаа" if cached else "байхгүй", ", ".join(model.upper() for model in models))
                    continue
                if action == "evaluate" and any(not (partition / model).is_dir() for model in models):
                    raise FileNotFoundError(f"Matching training jobs are incomplete: {partition}")
                cache = ft.prepare(output, split, spec, allow_fit=action == "train", embeddings_root=resolved_embeddings)
                prepared = None
                for index, model in enumerate(models, start=(len(planned) - 1) * len(models) + 1):
                    job = f"Job {index}/{total} | Task={task}, seed={seed}, fold={fold_label}, model={model.upper()}"
                    LOGGER.info("%s | %s төлөвийг шалгаж байна.", job, label)
                    directory = partition / model
                    identity = {**common, "model": model, "embedding_sha256": cache[-1]["embedding_sha256"],
                                "vocab_size": len(cache[0])}
                    identity["job_sha256"] = fingerprint(identity)
                    with job_lock(partition / f".{model}.lock", wait_seconds=60):
                        complete = _completed(directory, identity)
                        if action == "train":
                            if complete is not None:
                                LOGGER.info("%s | Дууссан сургалтыг алгаслаа.", job)
                                skipped += 1
                                continue
                            LOGGER.info("%s | BiLSTM сургалт эхэллээ.", job)
                            if prepared is None:
                                prepared = ft.prepare_frames(split, config, cache)
                            with TemporaryDirectory(dir=partition) as temp:
                                stage = Path(temp) / model
                                stage.mkdir()
                                validation = trainer.train(stage, config, model, split, identity, prepared, device)
                                write_json(stage / "config.json",
                                           {"identity": identity, "settings": config, "split": split.identity,
                                            "validation_sha256": fingerprint(validation), "files": _digests(stage, TRAIN_FILES)})
                                write_json(stage / "metrics.json", {"validation": validation})
                                stage.rename(directory)
                            LOGGER.info("%s | Шилдэг checkpoint-ийн байрлал: %s", job, directory / "best_model.pt")
                            trained += 1
                        else:
                            _, metrics = complete
                            if "test" in metrics:
                                LOGGER.info("%s | Дууссан үнэлгээг алгаслаа.", job)
                                skipped += 1
                                continue
                            LOGGER.info("%s | Test үнэлгээ эхэллээ. Мөр=%d", job, rows["test"])
                            test = evaluation.evaluate(directory, split, config, model, identity, cache, device)
                            write_json(directory / "metrics.json", {**metrics, "test": test, "test_sha256": fingerprint(test),
                                                                   "test_files": _digests(directory, TEST_FILES)})
                            LOGGER.info("%s | Test үнэлгээ дууслаа. Accuracy=%.6f, Macro-F1=%.6f, "
                                        "checkpoint Epoch=%d", job, test["accuracy"], test["macro_f1"], test["epoch"])
                            evaluated += 1
                del cache, prepared
    LOGGER.info("Ажлын дүн. Төлөвлөсөн=%d, сургасан=%d, үнэлсэн=%d, алгассан=%d",
                total, trained, evaluated, skipped)
    return {"action": action, "dry_run": dry_run, "protocol": protocol, "splits": len(planned),
            "neural_jobs": len(planned) * len(models), "fasttext_fits_needed": missing if action == "train" else 0,
            "trained": trained, "evaluated": evaluated, "skipped_completed": skipped, "plan": planned}
