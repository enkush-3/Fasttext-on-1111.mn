"""FastText + BiLSTM + Attention inference CLI and programmatic predictor."""

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import fasttext_builder as ft
from src.preprocessing.cleaner import AGENCIES, BINARY_LABELS, clean_text
from src.train.evaluation import infer
from src.train.trainer import load as load_checkpoint
from src.utils.config import load_config, resolve_project_path
from src.utils.io import MODELS, TASKS, artifact_path, csv, file_sha256, read_json, select_device, write_json
from src.utils.logger import run_logging
from src.utils.run_context import (
    LOCAL_TIMEZONE,
    VALID_RUN_TYPES,
    allocate_run,
    append_run_index,
    resolve_artifact_dir,
)

LOGGER = logging.getLogger("research.predict")
TASK_LABELS = {"binary": list(BINARY_LABELS), "agency12": list(AGENCIES)}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = shifted - np.max(shifted)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _close_memmap(array: np.ndarray) -> None:
    mmap_obj = getattr(array, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except OSError:
            pass


def _resolve_cache_dir(
    embeddings_root: Path,
    model_dir: Path,
    task: str,
    protocol: str,
    cache_sha: str,
    *,
    run_dir: Path | None = None,
) -> Path:
    suffix = Path(task) / protocol / cache_sha[:16]
    candidates = [embeddings_root / suffix]
    if run_dir is not None:
        candidates.append(run_dir / "embeddings" / suffix)
    if len(model_dir.parents) > 5:
        candidates.append(model_dir.parents[5] / "embeddings" / suffix)
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"Matching FastText cache not found in {[str(c) for c in candidates]}")


def _load_embedding_cache(cache_dir: Path, expected_embedding_sha: str, expected_vocab_size: int):
    """Load verified FastText vocab, matrix, and n-gram weights for inference."""
    manifest = read_json(cache_dir / "manifest.json")
    for name, digest in manifest["files"].items():
        if file_sha256(cache_dir / name) != digest:
            raise ValueError(f"FastText cache file fingerprint mismatch: {cache_dir / name}")
    vocab = read_json(cache_dir / "vocab.json")
    matrix_mm = np.load(cache_dir / "matrix.npy", mmap_mode="r", allow_pickle=False)
    ngrams_mm = np.load(cache_dir / "ngrams.npy", mmap_mode="r", allow_pickle=False)
    try:
        if len(vocab) != expected_vocab_size or ft.matrix_hash(matrix_mm) != expected_embedding_sha:
            raise ValueError(f"FastText cache does not match checkpoint embedding identity: {cache_dir}")
        return vocab, matrix_mm, ngrams_mm, manifest
    except Exception:
        _close_memmap(matrix_mm)
        _close_memmap(ngrams_mm)
        raise


def find_model_checkpoint(run_dir: Path, task: str, model: str) -> Path | None:
    """Locate a trained checkpoint directory (<partition>/<model>) under a run directory."""
    patterns = (
        f"runs/{task}/*/*/*/*/{model}/best_model.pt",
        f"{task}/*/*/*/*/{model}/best_model.pt",
    )
    for pattern in patterns:
        candidates = sorted(
            p.parent for p in run_dir.glob(pattern) if (p.parent / "config.json").is_file()
        )
        if candidates:
            chosen = candidates[-1]
            if len(candidates) > 1:
                LOGGER.info("Олон checkpoint олдсон (%d); сонгогдсон: %s", len(candidates), chosen)
            return chosen
    return None


def predict_from_checkpoint(
    text: str,
    model_dir: Path,
    embeddings_root: Path,
    *,
    device_name: str = "auto",
    batch_size: int = 32,
    cleaned_text: str | None = None,
    run_dir: Path | None = None,
) -> dict:
    """Run FastText OOV encoding + BiLSTM inference from one verified checkpoint directory."""
    cleaned = cleaned_text if cleaned_text is not None else clean_text(text)
    if not cleaned:
        raise ValueError("Цэвэрлэсний дараа текст хоосон эсвэл шаардлага хангахгүй байна (кирилл, 2–500 үг).")

    record = read_json(model_dir / "config.json")
    identity = record["identity"]
    settings = record["settings"]
    task = identity["task"]
    model_name = identity["model"]
    labels = TASK_LABELS.get(task)
    if labels is None:
        raise ValueError(f"Unsupported task in checkpoint config: {task}")

    cache_dir = _resolve_cache_dir(
        embeddings_root, model_dir, task, identity["protocol"], identity["cache_sha256"], run_dir=run_dir
    )
    vocab, matrix_mm, ngrams_mm, _ = _load_embedding_cache(
        cache_dir, identity["embedding_sha256"], identity["vocab_size"]
    )
    try:
        tokens, table, oov_stats = ft.prepare_inputs(
            [cleaned], vocab, matrix_mm, ngrams_mm, settings["fasttext"], settings["bilstm"]["max_len"]
        )
        table_copy = np.array(table, dtype=np.float32, copy=True)
    finally:
        _close_memmap(matrix_mm)
        _close_memmap(ngrams_mm)

    device = select_device({"training": {"device": device_name}})
    network, epoch = load_checkpoint(
        model_dir / "best_model.pt", settings, model_name, table_copy, len(labels), identity, device
    )
    logits = infer(network, tokens, batch_size, device)[0]
    probs = _softmax(logits)
    order = np.argsort(probs)[::-1]
    ranked = [{"label": labels[i], "probability": float(probs[i])} for i in order]
    return {
        "task": task,
        "model": model_name,
        "checkpoint": str(model_dir / "best_model.pt"),
        "checkpoint_epoch": int(epoch),
        "clean_text": cleaned,
        "predicted_label": ranked[0]["label"],
        "confidence": ranked[0]["probability"],
        "scores": ranked,
        "oov": oov_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="11-11.mn FastText + BiLSTM prediction CLI")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Ангилах нэг монгол текст")
    source.add_argument("--file", type=Path, help="UTF-8 текст файл")
    parser.add_argument("--task", choices=(*TASKS, "all"), default=None)
    parser.add_argument("--model", choices=(*MODELS, "all"), type=str.lower, default=None)
    parser.add_argument("--run-type", choices=VALID_RUN_TYPES, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="Тодорхой artifacts/<run_type>/.../<NNN> хавтас")
    parser.add_argument("--embeddings-dir", type=Path, default=None, help="FastText embeddings хавтас")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Шууд загварын хавтас (best_model.pt байрлах)")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--config", default=None)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config, stage="predict")
    pred_cfg = cfg.get("predict", {})
    task_arg = args.task or pred_cfg.get("default_task", "all")
    model_arg = (args.model or pred_cfg.get("default_model", "e3")).lower()
    run_type = args.run_type or pred_cfg.get("default_run_type", "holdout")
    top_k = args.top_k if args.top_k is not None else int(pred_cfg.get("top_k", 3))
    device_name = args.device or pred_cfg.get("device", "auto")
    batch_size = int(pred_cfg.get("batch_size", 32))
    min_len = int(pred_cfg.get("min_text_len", 5))

    if top_k < 1:
        parser.error("--top-k нь 1-ээс багагүй байна.")

    paths = cfg["paths"]
    logs_root = artifact_path(resolve_project_path(paths.get("logs_dir", "logs")))
    outputs_root = artifact_path(resolve_project_path(paths.get("outputs_dir", "outputs")))
    artifacts_root = artifact_path(resolve_project_path(paths.get("artifacts_dir", "artifacts")))
    embeddings_root = artifact_path(args.embeddings_dir) if args.embeddings_dir else (artifacts_root / "embeddings")

    ctx = allocate_run("predict", logs_root=logs_root, outputs_root=outputs_root, run_type=run_type)
    meta = ctx.to_metadata(task=task_arg, status="running", extra={"model": model_arg})
    write_json(ctx.output_dir / "run_meta.json", meta)

    with run_logging(ctx.log_dir):
        try:
            raw_text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
            cleaned = clean_text(raw_text)
            if len(cleaned) < min_len:
                raise ValueError(f"Цэвэрлэсэн текст хэт богино байна (хамгийн багадаа {min_len} тэмдэгт).")

            results = []
            if args.checkpoint is not None:
                ckpt_dir = artifact_path(args.checkpoint.parent if args.checkpoint.is_file() else args.checkpoint)
                meta["artifact_dir"] = str(ckpt_dir)
                results.append(
                    predict_from_checkpoint(
                        raw_text, ckpt_dir, embeddings_root,
                        device_name=device_name, batch_size=batch_size, cleaned_text=cleaned,
                    )
                )
            else:
                run_dir = artifact_path(resolve_artifact_dir(artifacts_root, run_type, args.run_dir))
                meta["artifact_dir"] = str(run_dir)
                tasks = TASKS if task_arg == "all" else (task_arg,)
                models = MODELS if model_arg == "all" else (model_arg,)
                for task in tasks:
                    for model in models:
                        model_dir = find_model_checkpoint(run_dir, task, model)
                        if model_dir is None:
                            if task_arg == "all" or model_arg == "all":
                                continue
                            raise FileNotFoundError(
                                f"Checkpoint олдсонгүй: task={task}, model={model}, run_dir={run_dir}. "
                                "Эхлээд `python main.py train` ажиллуулна уу."
                            )
                        results.append(
                            predict_from_checkpoint(
                                raw_text, model_dir, embeddings_root,
                                device_name=device_name, batch_size=batch_size, cleaned_text=cleaned, run_dir=run_dir,
                            )
                        )
                if not results:
                    raise FileNotFoundError(f"Ямар ч сургасан checkpoint олдсонгүй: {run_dir}")

            payload = {
                "run_id": ctx.run_id,
                "raw_text": raw_text,
                "clean_text": cleaned,
                "top_k": top_k,
                "predictions": results,
            }
            write_json(ctx.output_dir / "prediction.json", payload)
            flat_rows = [
                {
                    "run_id": ctx.run_id,
                    "task": item["task"],
                    "model": item["model"],
                    "predicted_label": item["predicted_label"],
                    "confidence": item["confidence"],
                    "checkpoint_epoch": item["checkpoint_epoch"],
                    "oov_rate": item["oov"]["oov_rate"],
                    "top_k_summary": "; ".join(f"{s['label']}:{s['probability']:.4f}" for s in item["scores"][:top_k]),
                }
                for item in results
            ]
            csv(ctx.output_dir / "prediction.csv", pd.DataFrame(flat_rows))

            meta["status"] = "completed"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.info("Predict дууслаа. Нийт=%d, гаралт=%s", len(results), ctx.output_dir)
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        except KeyboardInterrupt:
            meta["status"] = "interrupted"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("Predict хэрэглэгчийн хүсэлтээр тасалдлаа.")
            return 130
        except Exception as error:
            meta["status"] = "failed"
            meta["error"] = f"{type(error).__name__}: {error}"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("Predict хийхэд алдаа гарлаа.")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
