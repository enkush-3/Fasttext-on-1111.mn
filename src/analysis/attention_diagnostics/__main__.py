"""Run attention diagnostics independently of the training CLI."""

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
import re

import pandas as pd

from src.analysis.attention_diagnostics import comparisons, figures, inputs, output, weights
from src.utils.logger import command_logging
from src.utils.config import load_config
from src.utils.io import ROOT, TASKS, artifact_path, fingerprint, select_device, write_json

LOGGER = logging.getLogger("research.attention_diagnostics")
STAGES = ("statistics", "extract", "entropy", "head-diversity", "error-analysis", "report")


def _source():
    return fingerprint({path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for path in Path(__file__).parent.glob("*.py")})


def execute(args, archive, destination, plan, cfg, tasks):
    scope = {"tasks": list(tasks), "archive_sha256": plan["archive_sha256"],
             "execution_source_sha256": plan["execution_source_sha256"], "diagnostics_sha256": _source()}
    stages = STAGES if args.command == "all" else (args.command,)
    cached, completed = {}, []
    want_raw = "error-analysis" in stages and not (destination / "error-analysis").exists()

    def cohort():
        if not cached:
            raw_sha = cfg["dataset"]["raw_sha256"]
            raw = ROOT / cfg["paths"]["raw_csv"] if want_raw else None
            for task in tasks:
                LOGGER.info("Өмнөх %s prediction болон split-ийг баталгаажуулж байна.", task)
                cached[task] = inputs.blocks(archive, task, raw_sha, raw_path=raw)
        return cached

    for step in stages:
        LOGGER.info("Attention diagnostics үе шат: %s.", step)
        with output.stage_directory(destination, step, scope) as stage:
            if stage is None:
                LOGGER.info("Баталгаажсан diagnostics гаралтыг ашиглалаа. %s.", step)
                completed.append({"stage": step, "status": "reused"})
                continue
            if step in ("statistics", "error-analysis"):
                records = {}
                analyze = comparisons.statistics if step == "statistics" else comparisons.errors
                for blocks, _ in cohort().values():
                    for name, rows in analyze(blocks).items():
                        records.setdefault(name, []).extend(rows)
                output.tables(stage, records)
                write_json(stage / "length_boundaries.json", {task: parts[1] for task, parts in cached.items()})
            elif step == "extract":
                all_blocks = [block for blocks, _ in cohort().values() for block in blocks]
                device = select_device({"training": {"device": args.device}})
                examples, parity = weights.extract(stage, archive, all_blocks, device, args.batch_size)
                figures.example_plots(stage, pd.DataFrame(examples))
                write_json(stage / "parity_summary.json", {**parity, "device": str(device), "batch_size": args.batch_size})
                write_json(stage / "length_boundaries.json", {task: parts[1] for task, parts in cached.items()})
            elif step in ("entropy", "head-diversity"):
                extraction = destination / "extract"
                output.verify_stage(extraction, scope)
                summary = output.summarize_entropy if step == "entropy" else output.summarize_diversity
                summary(stage, extraction)
            else:
                for dependency in STAGES[:-1]:
                    output.verify_stage(destination / dependency, scope)
                output.report(stage, destination, plan)
            completed.append({"stage": step, "status": "completed"})
    return {"output": str(destination), "stages": completed}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Өмнөх Binary, Agency12 үнэлгээний attention diagnostics")
    parser.add_argument("command", choices=("dry-run", *STAGES, "all"))
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--run-id", default="v1", help="Шинэ тайланг тусгаарлах нэр")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.run_id):
        parser.error("batch-size эерэг, run-id нь 1–40 жижиг үсэг, тоо, - эсвэл _ байна.")
    tasks = TASKS if args.task == "all" else (args.task,)
    cfg = load_config()
    archive = artifact_path(ROOT / cfg["paths"].get("archive_dir", "outputs/archive") / "research_results" / "artifacts" / "research")
    outputs_root = artifact_path(ROOT / cfg["paths"].get("outputs_dir", "outputs"))
    logs_root = artifact_path(ROOT / cfg["paths"].get("logs_dir", "logs"))
    base = outputs_root / "analysis" / "attention_diagnostics"
    destination = base / args.run_id
    if args.command == "dry-run":
        plan = inputs.dry_plan(archive, tasks, batch_size=args.batch_size)
        result = {"output": str(destination), **plan}
    else:
        if artifact_path(base) != base or artifact_path(destination) != destination:
            raise ValueError("Attention diagnostics output must stay in its dedicated output directory")
        with command_logging(logs_root, "analysis", args.task):
            try:
                plan = inputs.dry_plan(archive, tasks, batch_size=args.batch_size)
                result = execute(args, archive, destination, plan, cfg, tasks)
            except Exception:
                LOGGER.exception("Attention diagnostics ажиллагаанд алдаа гарлаа.")
                return 1
    print(json.dumps({"command": args.command, **result}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
