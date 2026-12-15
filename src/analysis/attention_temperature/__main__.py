"""Inference-only CLI for the original Research temperature sensitivity study."""

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.attention_diagnostics import inputs, output, weights
from src.analysis.attention_temperature import report, runner
from src.analysis.attention_temperature.pooling import TEMPERATURES, condition
from src.utils.logger import command_logging
from src.utils.config import load_config
from src.utils.io import ROOT, TASKS, artifact_path, csv, fingerprint, select_device, write_json

LOGGER = logging.getLogger("research.attention_temperature")


def source_identity():
    paths = [*Path(__file__).parent.glob("*.py"),
             *(Path(module.__file__) for module in (inputs, output, weights))]
    return fingerprint({path.relative_to(ROOT).as_posix(): sha256(
        path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths})


def plan_experiment(root, batch_size):
    plan = inputs.dry_plan(root, TASKS, batch_size=batch_size)
    prior, seal = runner.reference_seal(root, plan, verify_files=False)
    return {**plan, "prior_entropy_stage_sha256": seal["sha256"], "prior_entropy_rows_file_bytes": prior.stat().st_size,
            "conditions": [condition(t) for t in TEMPERATURES],
            "encoder_batches": plan["attention_batches"],
            "temperature_batch_evaluations": plan["attention_batches"] * len(TEMPERATURES),
            "temperature_document_evaluations": plan["attention_document_passes"] * len(TEMPERATURES),
            "previous_entropy_content_verified": False}


def _run(args, root, destination, cfg, plan):
    scope = {key: plan[key] for key in ("archive_sha256", "execution_source_sha256", "prior_entropy_stage_sha256")}
    scope["temperature_source_sha256"] = source_identity()
    analysis = destination / "analysis"
    statuses = {}
    if args.command != "report":
        with output.stage_directory(destination, "analysis", scope) as stage:
            if stage is None:
                statuses["analysis"] = "reused"
            else:
                prior_path, seal = runner.reference_seal(root, plan, verify_files=True)
                if seal["sha256"] != scope["prior_entropy_stage_sha256"]:
                    raise ValueError("Prior entropy seal changed during preparation")
                prior = runner.read_prior_entropy(prior_path)
                device = select_device({"training": {"device": args.device}})
                for i, task in enumerate(TASKS):
                    blocks, _ = inputs.blocks(root, task, cfg["dataset"]["raw_sha256"])
                    results = runner.evaluate(root, blocks, prior, device, args.batch_size)
                    for name, rows in results.items():
                        pd.DataFrame(rows).to_csv(stage / name, mode="a" if i else "w", header=not i,
                                                  index=False, encoding="utf-8", lineterminator="\n")
                    del blocks, results
                bounds = runner.HIST_EDGES
                csv(stage / "score_histogram_bins.csv", pd.DataFrame(
                    {"bin": np.arange(len(bounds) - 1), "lower_inclusive": bounds[:-1], "upper_exclusive": bounds[1:]}))
                write_json(stage / "run.json", {"plan": plan, "device": str(device), "batch_size": args.batch_size,
                                                "baseline_parity_passed": True, "prior_entropy_verified": True})
                statuses["analysis"] = "completed"
    if args.command in ("report", "all"):
        output.verify_stage(analysis, scope)
        with output.stage_directory(destination, "report", scope) as stage:
            if stage is None:
                statuses["report"] = "reused"
            else:
                report.write(stage, analysis, plan)
                statuses["report"] = "completed"
    return {"output": str(destination), "stages": statuses}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Өмнөх Binary болон Agency12 attention temperature шинжилгээ")
    parser.add_argument("command", choices=("dry-run", "diagnostics", "sensitivity", "report", "all"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size эерэг утгатай байна")
    cfg = load_config()
    root = artifact_path(ROOT / cfg["paths"].get("archive_dir", "outputs/archive") / "research_results" / "artifacts" / "research")
    outputs_root = artifact_path(ROOT / cfg["paths"].get("outputs_dir", "outputs"))
    logs_root = artifact_path(ROOT / cfg["paths"].get("logs_dir", "logs"))
    destination = outputs_root / "analysis" / "attention_temperature" / "v1"
    if args.command == "dry-run":
        result = {"output": str(destination), **plan_experiment(root, args.batch_size)}
    else:
        if artifact_path(destination.parent) != destination.parent or artifact_path(destination) != destination:
            raise ValueError("Temperature output must stay inside its dedicated output directory")
        with command_logging(logs_root, "analysis", "all"):
            try:
                plan = plan_experiment(root, args.batch_size)
                result = _run(args, root, destination, cfg, plan)
            except Exception:
                LOGGER.exception("Attention temperature ажиллагаанд алдаа гарлаа.")
                return 1
    print(json.dumps({"command": args.command, **result}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
