"""Unified CLI for the 11-11.mn FastText + BiLSTM + Attention pipeline."""

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import pandas as pd

from src.utils.config import load_config, resolve_project_path
from src.utils.io import MODELS, PROTOCOLS, ROOT, TASKS, artifact_path, csv, file_sha256, write_json
from src.utils.logger import run_logging
from src.utils.run_context import (
    LOCAL_TIMEZONE,
    VALID_RUN_TYPES,
    allocate_run,
    append_run_index,
    normalize_run_type,
    resolve_artifact_dir,
    update_latest_artifact,
)

LOGGER = logging.getLogger("research.cli")
ACTIONS = {
    "prepare": "Өгөгдөл бэлтгэх",
    "preprocess": "Өгөгдөл бэлтгэх",
    "train": "Сургалт",
    "evaluate": "Үнэлгээ",
    "report": "Тайлан",
    "analysis": "Шинжилгээ",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="11-11.mn FastText + BiLSTM + Attention pipeline")
    parser.add_argument("--config", default=None, help="Нэмэлт TOML тохиргооны зам")
    sub = parser.add_subparsers(dest="command", required=True)

    for action in ("prepare", "preprocess"):
        cmd = sub.add_parser(action, help="Түүхий CSV-ээс баталгаажсан Binary/Agency12 өгөгдөл бэлтгэх")
        cmd.add_argument("--task", choices=(*TASKS, "all"), required=True)
        cmd.add_argument("--dry-run", action="store_true", help="Зөвхөн raw CSV fingerprint шалгах")

    for action in ("train", "evaluate", "report"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--task", choices=(*TASKS, "all"), required=True)
        cmd.add_argument("--dry-run", action="store_true", help="Сургалт/үнэлгээ хийхгүйгээр төлөвлөх")
        cmd.add_argument("--protocol", choices=PROTOCOLS)
        cmd.add_argument("--run-dir", type=Path, default=None, help="Тодорхой artifacts/<run_type>/.../<NNN> хавтас")
        if action in ("train", "evaluate"):
            cmd.add_argument("--model", choices=(*MODELS, "all"), type=str.lower, default="all")
            cmd.add_argument("--seed", type=int, action="append", help="Seed сонгох (давтаж өгч болно)")
            cmd.add_argument("--fold", type=int, action="append", help="1-based CV fold (давтаж өгч болно)")
            cmd.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
            cmd.add_argument("--resume", action="store_true", help="Дууссан job-ийг алгасах")
            cmd.add_argument("--smoke", action="store_true", help="Smoke test горим (artifacts/smoke/ дотор хадгална)")
        if action == "report":
            cmd.add_argument("--run-type", choices=VALID_RUN_TYPES, default=None)

    pred = sub.add_parser("predict", help="Сургасан FastText + BiLSTM загвараар таамаглал хийх")
    pred.add_argument("predict_args", nargs=argparse.REMAINDER)

    anl = sub.add_parser("analysis", help="Post-hoc шинжилгээ, график болон 224 туршилтын нэгтгэл")
    anl.add_argument(
        "analysis_kind",
        choices=(
            "summarize",
            "length",
            "fixed-length",
            "petition-sensitivity",
            "long-text-feasibility",
            "percentile-feasibility",
            "attention-diagnostics",
            "attention-temperature",
        ),
    )
    anl.add_argument("analysis_args", nargs=argparse.REMAINDER)

    lt = sub.add_parser("longtext", help="Binary LongText (max_len=500) судалгааны CLI")
    lt.add_argument("longtext_args", nargs=argparse.REMAINDER)

    return parser


def _write_stage_csv(stage: str, output_dir: Path, result: dict) -> None:
    """Persist structured CSV output for prepare/train/evaluate (no plots)."""
    if stage == "prepare" and not result.get("dry_run"):
        rows = []
        for task, manifest in result.items():
            if isinstance(manifest, dict) and "rows" in manifest:
                rows.append({
                    "task": task,
                    "dataset_sha256": manifest.get("dataset_sha256", ""),
                    "development_rows": manifest["rows"].get("development", 0),
                    "test_rows": manifest["rows"].get("test", 0),
                    "classes": len(manifest.get("labels", [])),
                })
        if rows:
            csv(output_dir / "prepare_summary.csv", pd.DataFrame(rows))
    elif stage in ("train", "evaluate") and isinstance(result.get("plan"), list):
        rows = [
            {
                "task": item.get("task"),
                "protocol": item.get("protocol"),
                "seed": item.get("seed"),
                "fold": item.get("fold"),
                "models": ",".join(item.get("models", [])),
                "cached_embedding": item.get("cached_embedding"),
                "train_rows": item.get("rows", {}).get("train"),
                "val_rows": item.get("rows", {}).get("val"),
                "test_rows": item.get("rows", {}).get("test"),
                "directory": item.get("directory"),
            }
            for item in result["plan"]
        ]
        if rows:
            csv(output_dir / f"{stage}_jobs.csv", pd.DataFrame(rows))


def _dispatch_analysis(kind: str, extra_args: list[str]) -> int:
    if kind == "summarize":
        from src.analysis.summarize import main as fn
        return fn(extra_args)
    if kind == "length":
        from src.analysis.length import main as fn
        return fn(extra_args)
    if kind == "fixed-length":
        from src.analysis.fixed_length import main as fn
        fn(extra_args)
        return 0
    if kind == "petition-sensitivity":
        from src.analysis.petition_sensitivity import main as fn
        fn(extra_args)
        return 0
    if kind == "long-text-feasibility":
        from src.analysis.long_text_feasibility import main as fn
        fn(extra_args)
        return 0
    if kind == "percentile-feasibility":
        from src.analysis.percentile_feasibility import main as fn
        fn(extra_args)
        return 0
    if kind == "attention-diagnostics":
        from src.analysis.attention_diagnostics.__main__ import main as fn
        return fn(extra_args)
    if kind == "attention-temperature":
        from src.analysis.attention_temperature.__main__ import main as fn
        return fn(extra_args)
    raise ValueError(f"Unknown analysis kind: {kind}")


def _run(args, cfg: dict, ctx, *, data_root: Path, artifacts_root: Path) -> dict:
    tasks = TASKS if args.task == "all" else (args.task,)
    embeddings_root = artifacts_root / "embeddings"

    if args.command in ("prepare", "preprocess"):
        from src.preprocessing.cleaner import prepare

        raw_path = resolve_project_path(cfg["paths"]["raw_csv"])
        if args.dry_run:
            digest = file_sha256(raw_path)
            if digest != cfg["dataset"]["raw_sha256"]:
                raise ValueError("Raw CSV fingerprint mismatch")
            LOGGER.info("Эх CSV-ийн fingerprint таарлаа.")
            return {"action": "prepare", "raw_sha256": digest, "tasks": list(tasks), "dry_run": True}
        return {task: prepare(cfg, task, data_root) for task in tasks}

    if args.command == "report":
        from src.train.reporting import report

        run_type = args.run_type or normalize_run_type(args.protocol or "holdout")
        if args.run_dir is not None:
            art_dir = artifact_path(args.run_dir)
            runs_root = art_dir / "runs" if (art_dir / "runs").is_dir() else art_dir
        else:
            archive_runs = artifact_path(
                resolve_project_path(cfg["paths"].get("archive_dir", "outputs/archive"))
                / "research_results" / "artifacts" / "research" / "runs"
            )
            try:
                art_dir = artifact_path(resolve_artifact_dir(artifacts_root, run_type))
                runs_root = art_dir / "runs"
            except FileNotFoundError:
                runs_root = archive_runs
        return report(
            artifacts_root,
            tasks,
            (args.protocol,) if args.protocol else PROTOCOLS,
            dry_run=args.dry_run,
            repeat_seeds=cfg["protocol"]["repeat_seeds"],
            folds=cfg["protocol"]["folds"],
            data_root=data_root,
            runs_root=runs_root,
            summary_output_dir=ctx.output_dir,
        )

    from src.train import experiment

    protocol = args.protocol or "holdout"
    run_type = normalize_run_type(protocol, smoke=getattr(args, "smoke", False))
    if args.command == "train":
        art_dir = ctx.artifact_dir
        assert art_dir is not None
        result = experiment.execute(
            cfg,
            art_dir,
            action="train",
            tasks=tasks,
            models=MODELS if args.model == "all" else (args.model,),
            protocol=protocol,
            seeds=args.seed,
            folds=args.fold,
            device_name=args.device,
            dry_run=args.dry_run,
            data_root=data_root,
            embeddings_root=embeddings_root,
            runs_root=art_dir / "runs",
        )
        if not args.dry_run:
            update_latest_artifact(
                artifacts_root,
                run_type,
                art_dir,
                extra={"run_id": ctx.run_id, "tasks": list(tasks), "protocol": protocol},
            )
        return result

    art_dir = artifact_path(resolve_artifact_dir(artifacts_root, run_type, args.run_dir))
    return experiment.execute(
        cfg,
        art_dir,
        action="evaluate",
        tasks=tasks,
        models=MODELS if args.model == "all" else (args.model,),
        protocol=protocol,
        seeds=args.seed,
        folds=args.fold,
        device_name=args.device,
        dry_run=args.dry_run,
        data_root=data_root,
        embeddings_root=embeddings_root,
        runs_root=art_dir / "runs",
    )


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        from src.predict.predictor import main as predict_main
        extra = list(args.predict_args)
        if args.config is not None and "--config" not in extra:
            extra = ["--config", args.config, *extra]
        return predict_main(extra)
    if args.command == "analysis":
        return _dispatch_analysis(args.analysis_kind, args.analysis_args)
    if args.command == "longtext":
        from src.train.longtext.cli import main as longtext_main
        return longtext_main(args.longtext_args)

    stage = "prepare" if args.command in ("prepare", "preprocess") else ("analysis" if args.command == "report" else args.command)
    cfg = load_config(args.config, stage=stage)
    paths = cfg["paths"]
    logs_root = artifact_path(resolve_project_path(paths.get("logs_dir", "logs")))
    outputs_root = artifact_path(resolve_project_path(paths.get("outputs_dir", "outputs")))
    artifacts_root = artifact_path(resolve_project_path(paths.get("artifacts_dir", "artifacts")))
    data_root = artifact_path(resolve_project_path(paths.get("processed_dir", "data/processed")))

    protocol = getattr(args, "protocol", None) or ("all" if args.command == "report" else "holdout")
    run_type = (
        normalize_run_type(protocol, smoke=getattr(args, "smoke", False))
        if args.command in ("train", "evaluate")
        else None
    )
    existing_art = artifact_path(args.run_dir) if getattr(args, "run_dir", None) else None
    if args.command == "train" and existing_art is None and getattr(args, "resume", False) and not args.dry_run:
        try:
            existing_art = artifact_path(resolve_artifact_dir(artifacts_root, run_type))
        except FileNotFoundError:
            existing_art = None
    elif args.command == "train" and args.dry_run and existing_art is None:
        existing_art = artifacts_root / run_type / "_dry_run"
    elif args.command == "evaluate" and existing_art is None:
        try:
            existing_art = artifact_path(resolve_artifact_dir(artifacts_root, run_type))
        except FileNotFoundError:
            existing_art = None

    allocate_artifacts = args.command == "train" and not args.dry_run
    ctx = allocate_run(
        stage,
        logs_root=logs_root,
        outputs_root=outputs_root,
        artifacts_root=artifacts_root if allocate_artifacts else None,
        run_type=run_type,
        existing_artifact_dir=existing_art,
    )
    meta = ctx.to_metadata(task=args.task, status="running", extra={"command": args.command, "protocol": protocol, "dry_run": args.dry_run})
    write_json(ctx.output_dir / "run_meta.json", meta)
    persist_art_meta = ctx.artifact_dir is not None and args.command == "train" and not args.dry_run
    if persist_art_meta:
        write_json(ctx.artifact_dir / "run_meta.json", meta)

    action_label = ACTIONS[args.command]
    with run_logging(ctx.log_dir) as log_path:
        LOGGER.info("%s эхэллээ. Run=%s, task=%s, protocol=%s, log=%s", action_label, ctx.run_id, args.task, protocol, log_path)
        if args.dry_run:
            LOGGER.info("Төлөвлөлтийн горим: сургалт, үнэлгээ хийхгүй.")
        try:
            result = _run(args, cfg, ctx, data_root=data_root, artifacts_root=artifacts_root)
            write_json(ctx.output_dir / "result.json", result)
            _write_stage_csv(stage, ctx.output_dir, result)
            meta["status"] = "completed"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            if persist_art_meta:
                write_json(ctx.artifact_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.info("%s дууслаа. Гаралт=%s", action_label, ctx.output_dir)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        except KeyboardInterrupt:
            meta["status"] = "interrupted"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            if persist_art_meta:
                write_json(ctx.artifact_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("%s хэрэглэгчийн хүсэлтээр тасалдлаа.", action_label)
            return 130
        except Exception as error:
            meta["status"] = "failed"
            meta["error"] = f"{type(error).__name__}: {error}"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            if persist_art_meta:
                write_json(ctx.artifact_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("%s хийхэд алдаа гарлаа.", action_label)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
