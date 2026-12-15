"""CLI for the separate Binary LongText campaign."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import logging
from pathlib import Path

from src.train.longtext import data, jobs, report
from src.utils.logger import command_logging
from src.utils.config import load_config
from src.utils.io import MODELS, ROOT, artifact_path, fingerprint, source_sha256

LOGGER = logging.getLogger("research.longtext.cli")
DEFAULT_LEGACY_ROOT = Path(r"C:\Users\Naraa\11-11.mn")


def _experiment_settings(approved, extension):
    if (extension["protocol"] != {"seed": data.SEED, "folds": data.FOLDS}
            or extension["bilstm"] != {"max_len": 500} or approved["bilstm"]["max_len"] != 255
            or not approved["bilstm"]["freeze_embedding"]):
        raise ValueError("LongText нь баталгаажсан Research тохиргооноос зөвхөн max_len=500 ашиглана.")
    settings = deepcopy({name: approved[name] for name in ("fasttext", "bilstm", "attention")})
    settings["bilstm"]["max_len"] = extension["bilstm"]["max_len"]
    return settings


def longtext_extension(cfg: dict) -> dict:
    """Build the canonical LongText extension dict from train.toml [longtext]."""
    section = cfg.get("longtext", {})
    return {
        "paths": {"output": str(Path(cfg["paths"].get("artifacts_dir", "artifacts")) / "longtext")},
        "protocol": {"seed": section.get("seed", data.SEED), "folds": section.get("folds", data.FOLDS)},
        "bilstm": {"max_len": section.get("max_len", 500)},
    }


def _source():
    paths = [ROOT / "config/train.toml", *Path(__file__).parent.glob("*.py"),
             *(ROOT / "src" / "analysis" / f"{name}.py" for name in
               ("__init__", "long_text_feasibility", "long_text_history", "percentile_feasibility"))]
    return fingerprint({"research_source_sha256": source_sha256(),
                        "longtext": {p.relative_to(ROOT).as_posix(): sha256(
                            p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths if p.is_file()}})


def parser():
    result = argparse.ArgumentParser(description="Binary LongText судалгааны сургалт, үнэлгээ, тайлан")
    commands = result.add_subparsers(dest="command", required=True)
    for name, help_text in (
            ("prepare", "Өгөгдөл бэлтгэж, нэг нийтлэг outer holdout болон split-үүдийг түгжинэ."),
            ("dry-run", "Өгөгдлийн хүрэлцээ, split болон ажлын төлөвлөгөөг шалгана."),
            ("train", "Сонгосон FastText болон BiLSTM сургалтыг ажиллуулна."),
            ("evaluate", "Шилдэг checkpoint-оор test үнэлгээ хийнэ."),
            ("report", "Хадгалсан үнэлгээнээс нэгдсэн тайлан гаргана."),
            ("analyze", "Уртын давхцалгүй интервалын post-hoc шинжилгээ хийнэ.")):
        command = commands.add_parser(name, help=help_text)
        if name in ("prepare", "dry-run"):
            command.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT,
                                 help="Өмнөх B2 архивын root. Давхцлын аудитаар уншина.")
        if name in ("dry-run", "train", "evaluate"):
            command.add_argument("--percentile", type=str.upper, choices=(*data.PERCENTILES, "ALL"), default="ALL")
            command.add_argument("--model", type=str.lower, choices=(*MODELS, "all"), default="all")
            command.add_argument("--protocol", choices=(*data.PROTOCOLS, "all"), default="all", required=name != "dry-run")
            command.add_argument("--fold", type=int, choices=range(1, data.FOLDS + 1))
        if name in ("train", "evaluate"):
            command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            command.add_argument("--resume", action="store_true",
                                 help="Fingerprint таарсан дууссан ажлуудыг алгасна. Энэ нь default.")
    return result


def _run(args, output, approved, extension):
    settings, source = _experiment_settings(approved, extension), _source()
    folder = output / "data"
    archive = artifact_path(ROOT / approved["paths"].get("archive_dir", "outputs/archive") / "research_results" / "artifacts" / "research")
    if not archive.exists() and "output" in approved["paths"]:
        archive = artifact_path(ROOT / approved["paths"]["output"])
    command = args.command
    if command == "prepare" or (command == "dry-run" and not folder.exists()):
        if command == "prepare" and folder.exists():
            raise FileExistsError(f"LongText өгөгдөл аль хэдийн түгжигдсэн: {folder}")
        plan = data.real_plan(archive, approved, ROOT / approved["paths"]["raw_csv"], args.legacy_root)
        manifest = data.publish(output, plan, settings, source) if command == "prepare" else {
            **plan.audit, "positions": data.describe(plan)}
    else:
        manifest = data.open_manifest(folder, settings, source)
    keys = list(manifest["positions"])
    if command == "prepare":
        return {"dataset_sha256": manifest["dataset_sha256"],
                **jobs.planning_summary(manifest, manifest["positions"], keys, MODELS)}
    if command == "report":
        return report.summarize(output, settings, manifest, keys)
    if command == "analyze":
        return report.posthoc(output, settings, manifest, keys)
    percentile = args.percentile if args.percentile != "ALL" else "all"
    models = MODELS if args.model == "all" else (args.model,)
    keys = jobs.selection(manifest, percentile, args.protocol, args.fold)
    if command == "dry-run":
        if folder.exists():
            data.check_plan(folder, manifest, keys)
        cached = [key for key in keys if folder.exists() and
                  (jobs.embedding_path(output, jobs.embedding_spec(settings, manifest, key)) / "manifest.json").is_file()]
        summary = jobs.planning_summary(manifest, manifest["positions"], keys, models, cached=cached)
        LOGGER.info("Dry-run дууслаа. CV=%d, final=%d, FastText fit=%d, cache байгаа=%d.",
                    summary["planned_cv_neural_jobs"], summary["planned_final_neural_jobs"],
                    summary["planned_fasttext_fits"], len(cached))
        return summary
    return jobs.execute(output, settings, manifest, keys, models, action=command, device_name=args.device)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if getattr(args, "fold", None) is not None and args.protocol != "cv":
        cli.error("--fold сонголт --protocol cv үед ажиллана.")
    approved = load_config()
    extension = longtext_extension(approved)
    output = artifact_path(ROOT / extension["paths"]["output"])
    if output.parent != artifact_path(ROOT / approved["paths"].get("artifacts_dir", "artifacts")) or output.name != "longtext":
        cli.error("LongText гаралтын зам artifacts/longtext байна.")
    logs_root = artifact_path(ROOT / approved["paths"].get("logs_dir", "logs"))
    with command_logging(logs_root, args.command, getattr(args, "protocol", "none")):
        try:
            result = _run(args, output, approved, extension)
        except Exception:
            LOGGER.exception("LongText ажиллагаанд алдаа гарлаа.")
            return 1
        print(json.dumps({"command": args.command, **result}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
