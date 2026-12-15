"""Read-only reconstruction of the recorded Research and LongText evaluations."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.analysis import long_text_feasibility as feasibility
from src.analysis.attention_diagnostics import comparisons, inputs, output as seals
from src.analysis.attention_temperature import report as temperature_report
from src.train.longtext import data as long_data, report as long_report
from src.train.longtext.cli import _experiment_settings, _source as long_source, longtext_extension
from src.models import attention, bilstm as models, fasttext_builder
from src.preprocessing import cleaner as preprocessing, dataset
from src.train import trainer
from src.analysis.length import _lengths, _statistics
from src.train.evaluation import report_scores
from src.utils.config import load_config
from src.utils.io import IDENTITY, MODELS, TASKS, artifact_path, file_sha256, read_json, read_split

MEASURES = ("accuracy", "macro_f1", "micro_f1", "weighted_f1", "macro_precision", "macro_recall")
TASK_LABELS = {"binary": "Binary", "agency12": "Agency12"}
MODEL_LABELS = {model: model.upper() for model in MODELS}
ENCODING = "utf-8"


def table_agreement(actual, archived, keys, columns, *, tolerance=1e-10):
    """Compare keyed numeric outputs, including missing values and completeness."""
    def aligned(frame):
        table = frame[[*keys, *columns]].copy()
        for column in set(keys) & {"seed", "fold"}:
            table[column] = table[column].astype("Int64")
        return table.set_index(keys, verify_integrity=True).sort_index()
    left, right = aligned(actual), aligned(archived)
    pd.testing.assert_index_equal(left.index, right.index, check_names=False)
    np.testing.assert_allclose(left.to_numpy(float), right.to_numpy(float), rtol=0, atol=tolerance,
                               err_msg=f"Archived output disagrees: {columns}")


def _scores(frame, model, labels, true="true_label"):
    index = dict(zip(labels, range(len(labels))))
    result, _ = report_scores(frame[true].map(index).to_numpy(dtype=int), frame[model].map(index).to_numpy(dtype=int), labels)
    return {key: result[key] for key in MEASURES}


def _slot(frame):
    return frame.assign(fold=frame["fold"].fillna(0).astype(int))


class Evidence:
    """Paths, input hashes and sealed experiment context used by the paper."""

    def __init__(self, root, *, output_dir=None):
        self.root = Path(root).resolve()
        self.paper = Path(output_dir).resolve() if output_dir is not None else (self.root / "outputs" / "analysis" / "paper_audit")
        self.config = load_config()
        self.extension = longtext_extension(self.config)
        archive_base = self.root / self.config["paths"].get("archive_dir", "outputs/archive")
        self.research = artifact_path(archive_base / "research_results" / "artifacts" / "research")
        self.long = artifact_path(self.root / self.extension["paths"]["output"])
        self.diag = self.research / "analysis/attention_diagnostics/v1"
        self.temp = self.research / "analysis/attention_temperature/v1"
        self.raw = self.root / self.config["paths"]["raw_csv"]
        self.sources = {}

    def register(self, path, digest=None):
        """Register content hashes from direct reads or an already verified seal."""
        normal = str(path).removeprefix("\\\\?\\")
        key = Path(normal).relative_to(self.root).as_posix()
        if digest is None and key in self.sources:
            return self.sources[key]
        digest = digest or file_sha256(path)
        if key in self.sources and self.sources[key] != digest:
            raise ValueError(f"Input changed during notebook execution: {key}")
        self.sources[key] = digest
        return digest

    def frame(self, path, **kwargs):
        self.register(path)
        return pd.read_csv(path, **kwargs)

    def json(self, path):
        self.register(path)
        return read_json(path)

    def stage(self, path, expected):
        manifest = self.json(path / "stage.json")
        if any(manifest["scope"].get(key) != value for key, value in expected.items()):
            raise ValueError(f"Analysis archive scope mismatch: {path}")
        seals.verify_stage(path, manifest["scope"])
        for entry, digest in manifest["files"].items():
            self.register(path / entry, digest)
        return manifest


def datasets(ev):
    cfg = ev.config
    eligible, raw, source = feasibility._approved_population(ev.research, cfg, ev.raw)
    ev.register(ev.raw, source["raw_sha256"])
    folder = ev.research / "data/binary"
    binary_manifest = ev.json(folder / "manifest.json")
    ev.register(folder / "corpus.csv", binary_manifest["files"]["corpus"])
    raw_years = pd.to_numeric(preprocessing.feedback_year(raw["created_at"]), errors="coerce")
    observed_years = sorted(raw_years.dropna().astype(int).unique())
    records = [dict(task="binary", stage=stage, rows=count, unit="groups" if stage.endswith("groups_removed") else "rows")
               for stage, count in source["preprocessing"].items()]
    assert len(eligible) == source["preprocessing"]["binary_eligible"]
    agency, unique = preprocessing._clean_representatives(raw, "agency", lambda values: (
        values.where(values.isin(preprocessing.AGENCIES)), values))
    evidence = agency.groupby("text_hash", sort=False)["_evidence"].agg(lambda tags: frozenset().union(*tags))
    conflicts = evidence.index[evidence.map(lambda names: len(names) > 1 and not names.isdisjoint(preprocessing.AGENCIES))]
    agency_eligible = agency.loc[agency["label_name"].notna() & ~agency["text_hash"].isin(conflicts)].drop_duplicates("text_hash")
    records.extend(dict(task="agency12", stage=stage, rows=count, unit=unit) for stage, count, unit in (
        ("raw_rows", len(raw), "rows"), ("raw_unique", unique, "rows"), ("after_text_filters", len(agency), "rows"),
        ("conflict_groups_removed", len(conflicts), "groups"), ("whitelist_eligible", len(agency_eligible), "rows")))

    overview, lengths, classes, yearly, token_values = [], [], [], [], {}
    cohort = {}
    limit = cfg["bilstm"]["max_len"]
    for task in TASKS:
        manifest, dev, fixed = inputs._load_cohort(ev.research, task, cfg["dataset"]["raw_sha256"])
        cohort[task] = manifest, dev, fixed
        if task == "agency12":
            # Row ID and normalized hash are verified together, not as separate sets.
            pairs = set(zip(agency_eligible["row_id"].astype(str), agency_eligible["text_hash"]))
            expected = set(pd.concat([dev, fixed])[IDENTITY].itertuples(index=False, name=None))
            assert pairs == expected and len(conflicts) == manifest["preprocessing"]["conflict_groups_removed"]
        folder = ev.research / "data" / task
        ev.register(folder / "manifest.json")
        for name in ("development", "test", "test_ids"):
            ev.register(folder / f"{name}.csv", manifest["files"][name])
        overview.append({"task": task, "classes": len(manifest["labels"]), "total": len(dev) + len(fixed),
                         "development": len(dev), "fixed_test": len(fixed)})
        for scope, frame in (("development", dev), ("fixed_test", fixed), ("full_cohort", pd.concat([dev, fixed]))):
            clean = frame["clean_content"].str.split().str.len()
            token_values[task, scope] = clean.to_numpy()
            if scope != "full_cohort":
                certified = manifest["class_counts"]["test" if scope == "fixed_test" else scope]
                assert frame["label_name"].value_counts().to_dict() == certified
                classes.extend({"task": task, "split": scope, "label": k, "count": v, "share": v / len(frame)}
                               for k, v in certified.items())
                yearly.extend({"task": task, "split": scope, "label": cls, "year": year, "count": count}
                              for (cls, year), count in frame.groupby(["label_name", "year"]).size().items())
            lengths.extend({"task": task, "subset": scope, "token_type": kind, "rows": len(frame),
                            "truncated_rows": int(clean.gt(limit).sum()), **_statistics(series)}
                           for kind, series in (("original_tokens", clean), ("model_tokens", clean.clip(upper=limit))))
    lengths = pd.DataFrame(lengths)
    length_archive = ev.frame(ev.research / "analysis/length/length_statistics.csv")
    columns = ["rows", "minimum", "maximum", "mean", "median", "std", "p25", "p50", "p75", "p90", "p95", "p99"]
    table_agreement(lengths, length_archive, ["task", "subset", "token_type"], columns)
    return {"overview": pd.DataFrame(overview), "preprocessing": pd.DataFrame(records), "classes": pd.DataFrame(classes),
            "yearly": pd.DataFrame(yearly), "lengths": lengths, "token_values": token_values, "cohort": cohort,
            "year_range": (int(observed_years[0]), int(observed_years[-1])),
            "unparsed_years": int(raw_years.isna().sum())}


def main_runs(ev, data):
    """Recompute sealed test and pooled OOF scores; keep the two estimands separate."""
    scores, support, archive_oof, quartiles, paired = [], [], [], [], defaultdict(list)
    paired_slots, pooled, config_hashes = {}, [], set()
    approved = {name: ev.config[name] for name in ("fasttext", "bilstm", "attention")}
    plan = inputs.dry_plan(ev.research, TASKS, batch_size=32)
    for task in TASKS:
        manifest, dev, _ = data["cohort"][task]
        blocks, _ = inputs.blocks(ev.research, task, ev.config["dataset"]["raw_sha256"])
        _, bounds = _lengths(dev, approved["bilstm"]["max_len"])
        cv = defaultdict(list)
        for block in blocks:
            role = block.scope()
            base = block.runs["e1"]
            paired_slots[(task, role["protocol"], role["seed"], role["fold"] or 0)] = base.identity["split_sha256"]
            record = ev.json(base.path / "config.json")
            support.append({**role, **base.sizes, "split_sha256": base.identity["split_sha256"],
                            "corpus_rows": record["split"]["corpus_audit"]["corpus_rows"]})
            frame = block.frame
            if block.protocol == "cv":
                cv[block.seed].append(frame)
            length_groups = _lengths(frame, approved["bilstm"]["max_len"], bounds)[0]["length_group"]
            for model, run in block.runs.items():
                if run.settings != approved:
                    raise ValueError(f"Archive parameters differ from config/train.toml: {run.path}")
                config_hashes.add(run.identity["config_sha256"])
                ev.register(run.path / "config.json")
                ev.register(run.path / "metrics.json")
                ev.register(run.path / "predictions.csv", run.metrics["test_files"]["predictions.csv"])
                scores.append({**role, "model": model.upper(), "rows": len(frame), "best_epoch": run.metrics["test"]["epoch"],
                               "vocab_size": run.identity["vocab_size"], **_scores(frame, model, manifest["labels"])})
                for group, rows in frame.groupby(length_groups, sort=True):
                    sub_scores = _scores(rows, model, manifest["labels"])
                    quartiles.append({**role, "model": model.upper(), "length_group": group, "rows": len(rows),
                                      "min_class_support": int(rows["true_label"].value_counts().reindex(
                                          manifest["labels"], fill_value=0).min()), **sub_scores})
        for seed, folds in cv.items():
            oof = pd.concat(folds, verify_integrity=True)
            if len(folds) != 5 or set(oof.index) != set(dev["row_id"]):
                raise ValueError(f"{task} seed {seed}: incomplete OOF coverage")
            for model in MODELS:
                pooled.append({"task": task, "seed": seed, "model": model.upper(), "rows": len(oof),
                               **_scores(oof, model, manifest["labels"])})
        for name, rows in comparisons.statistics(blocks).items():
            paired[name].extend(rows)
        for protocol in ("cv", "holdout"):
            summary = ev.frame(ev.research / f"runs/{task}/{protocol}/summary.csv")
            paper_archive = ev.research / f"runs/{task}/{protocol}/summary.csv"
            tracked = ev.frame(paper_archive)
            persisted = summary.loc[summary["level"].eq("job") & summary["phase"].eq("test")].copy()
            archived = tracked.loc[tracked["level"].eq("job") & tracked["phase"].eq("test")]
            summary_keys = ["task", "protocol", "seed", "fold", "model"]
            summary_metrics = list(MEASURES[:4])
            table_agreement(_slot(persisted), _slot(archived), summary_keys, summary_metrics)
            persisted["model"] = persisted["model"].str.upper()
            actual = pd.DataFrame(scores).query("task == @task and protocol == @protocol")
            table_agreement(_slot(actual), _slot(persisted), summary_keys, summary_metrics)
            if protocol == "cv":
                archived_oof = summary.loc[summary["level"].eq("oof") & summary["phase"].eq("test")].copy()
                archived_oof["model"] = archived_oof["model"].str.upper()
                archive_oof.append(archived_oof)
    assert len(scores) == plan["prediction_files"] == 128 and len(config_hashes) == 1
    scores, pooled, quartiles = (pd.DataFrame(rows) for rows in (scores, pooled, quartiles))
    table_agreement(pooled, pd.concat(archive_oof), ["task", "seed", "model"], list(MEASURES[:4]))
    cv = (scores.query("protocol == 'cv'").groupby(["task", "model"])[list(MEASURES)]
          .agg(["mean", "std"]))
    cv.columns = [f"{key}_{'sample_sd' if stat == 'std' else stat}" for key, stat in cv.columns]
    cv = cv.reset_index()
    f1s = _slot(quartiles).pivot(index=["task", "protocol", "seed", "fold", "length_group"], columns="model",
                          values="macro_f1").reset_index()
    # Holdout fold IDs are missing. Give the pairing key the explicit holdout position 0.
    f1s = _slot(f1s)
    length_gains = f1s.melt(id_vars=["task", "protocol", "seed", "fold", "length_group", "E1"],
                           value_vars=["E2", "E3", "E4"], var_name="model", value_name="macro_f1")
    length_gains["gain_pp"] = (length_gains["macro_f1"] - length_gains["E1"]) * 100
    return {"scores": scores, "support": pd.DataFrame(support), "cv": cv,
            "holdout": scores.query("protocol == 'holdout'").copy(), "oof": pooled,
            "length_jobs": quartiles, "length_gains": length_gains, "plan": plan,
            "stats": {key: pd.DataFrame(rows) for key, rows in paired.items()}, "split_hashes": paired_slots}


def parameters(ev, main):
    """Verify the archived settings against TOML and the actual model classes."""
    for file in ("config/preprocessing.toml", "config/train.toml", "src/preprocessing/dataset.py",
                 "src/preprocessing/cleaner.py", "src/models/attention.py", "src/models/bilstm.py",
                 "src/train/trainer.py", "src/models/fasttext_builder.py"):
        ev.register(ev.root / file)
    assert inputs.verify_source() == main["plan"]["execution_source_sha256"]
    approved = {name: ev.config[name] for name in ("fasttext", "bilstm", "attention")}
    long_cfg = _experiment_settings(ev.config, ev.extension)
    table = pd.DataFrame({"section": section, "parameter": key,
                          "Research": str(value), "LongText": str(long_cfg[section][key])}
                         for section, values in approved.items() for key, value in values.items())
    matrix = np.zeros((2, approved["fasttext"]["vector_size"]), dtype=np.float32)
    rows = []
    for task, classes in (("binary", 2), ("agency12", len(preprocessing.AGENCIES))):
        for model, pooling_type in zip(MODELS, (attention.MaskedMean, attention.AdditiveAttention,
                                               attention.DotProductPooling, attention.MultiheadQueryPooling)):
            network = models.Classifier(approved, model, matrix, classes)
            assert isinstance(network.pooling, pooling_type) and not network.embedding.weight.requires_grad
            assert all(isinstance(layer, torch.nn.LSTM) and layer.bidirectional and layer.dropout == 0
                       for layer in (network.lstm, network.second_lstm))
            if model == "e4":
                assert network.pooling.attention.head_dim == approved["attention"]["projection_dim"] // approved["attention"]["heads"]
            assert network.classifier.out_features == classes
            rows.append({"task": task, "model": model.upper(), "pooling": pooling_type.__name__,
                         "trainable": sum(p.numel() for p in network.parameters() if p.requires_grad),
                         "pooling_trainable": sum(p.numel() for p in network.pooling.parameters()),
                         "hidden_first_direction": network.lstm.hidden_size, "hidden_second_direction": network.second_lstm.hidden_size,
                         "second_input": network.second_lstm.input_size, "pooled_dim": network.hidden_head[0].in_features,
                         "dense_dim": network.hidden_head[0].out_features, "classes": network.classifier.out_features})
    import inspect
    builder = inspect.getsource(fasttext_builder.prepare_inputs)
    source = inspect.getsource(trainer.train)
    for evidence in ("torch.optim.Adam(", "nn.CrossEntropyLoss(", 'validation["macro_f1"] > best["macro_f1"]',
                     "clip_grad_norm_", "error_if_nonfinite=True"):
        assert evidence in source
    assert "ft_ngram_hashes" in builder
    mechanisms = pd.DataFrame([
        {"fact": "Optimizer / loss", "value": "Adam / CrossEntropyLoss (logits)", "source": "research/trainer.py"},
        {"fact": "Checkpoint selection", "value": "Validation Macro-F1; early stopping", "source": "research/trainer.py"},
        {"fact": "OOV", "value": "Trained FastText subword inference; UNK fallback", "source": "research/fasttext_builder.py"},
        {"fact": "Recurrent layer dropout", "value": "0; explicit interlayer dropout is distinct", "source": "research/models.py"},
    ])
    return table, pd.DataFrame(rows), mechanisms


def verify_statistics(ev, main):
    scope = {key: main["plan"][key] for key in ("archive_sha256", "execution_source_sha256")}
    ev.stage(ev.diag / "statistics", scope)
    for name, frame in main["stats"].items():
        archived = ev.frame(ev.diag / "statistics" / name)
        keys = ["task", "model"] + (["seed", "fold"] if name == "cv_paired_folds.csv" else [])
        numeric = [key for key in frame.select_dtypes(include=np.number).columns if key not in keys]
        table_agreement(frame, archived, keys, numeric)
    return main["stats"]


def longtext_runs(ev):
    root = ev.long
    settings = _experiment_settings(ev.config, ev.extension)
    manifest = long_data.open_manifest(root / "data", settings, long_source())
    ev.register(root / "data/manifest.json")
    assert len(manifest["positions"]) == 24 and not any(v["blocked"] for v in manifest["percentiles"].values())
    score_rows, supports, cohorts, posthoc, pooled, pairs = [], [], [], [], [], []
    per_percentile = defaultdict(lambda: {"cv": [], "holdout": None})
    for key, block, runs in long_report.prediction_blocks(root, settings, manifest, list(manifest["positions"])):
        percentile, position = key.split("/")
        protocol = "cv" if position.startswith("cv-") else "holdout"
        fold = int(position[3:]) if protocol == "cv" else 0
        cutoff = manifest["percentiles"][percentile]["cutoff"]
        expected = manifest["positions"][key]
        path = root / "data/splits" / f"{key}.csv"
        ev.register(path, expected["sha256"])
        scope = {"percentile": percentile, "cutoff": cutoff, "protocol": protocol, "fold": fold}
        supports.extend({**scope, "role": role, "rows": count,
                         **{k.lower(): v for k, v in expected["support"][role].items()}}
                        for role, count in expected["rows"].items())
        registry = per_percentile[percentile]
        if protocol == "cv":
            registry["cv"].append(block)
        else:
            registry["holdout"] = block
        base = _scores(block, "e1", manifest["labels"])["macro_f1"]
        for model in MODELS:
            config, metrics = runs[model]
            path = root / "runs" / key / model
            ev.register(path / "config.json")
            ev.register(path / "metrics.json")
            ev.register(path / "predictions.csv", metrics["test_files"]["predictions.csv"])
            actual = _scores(block, model, manifest["labels"])
            np.testing.assert_allclose(list(actual.values()), [metrics["test"][k] for k in actual], rtol=0, atol=1e-12)
            score_rows.append({**scope, "model": model.upper(), "rows": len(block), "best_epoch": metrics["test"]["epoch"],
                               "split_sha256": config["identity"]["split_sha256"], **actual,
                               "gain_pp": 100 * (actual["macro_f1"] - base)})
            if model != "e1":
                pairs.append({**scope, "model": model.upper(), "delta_macro_f1_pp": 100 * (actual["macro_f1"] - base)})
    for percentile, record in per_percentile.items():
        cuts = long_report.intervals(manifest["percentiles"])
        expected = long_report._expected_development(root, manifest, percentile)
        for model in MODELS:
            frame = long_report._pool(record["cv"], model, manifest["labels"], expected)
            pooled.append({"percentile": percentile, "model": model.upper(), "oof_rows": len(frame),
                           **{f"pooled_oof_{k}": v for k, v in _scores(frame, model, manifest["labels"]).items()}})
        frame = pd.concat(record["cv"], verify_integrity=True)
        posthoc.extend(long_report._interval_rows(frame, manifest["labels"], cuts, percentile, "cv_oof"))
        posthoc.extend(long_report._interval_rows(record["holdout"], manifest["labels"], cuts, percentile, "holdout"))
        item = manifest["percentiles"][percentile]
        cohorts.append({"percentile": percentile, "cutoff": item["cutoff"],
                        **{name: group["rows"] for name, group in item["distributions"].items()}})
    summary = ev.json(root / "report/summary.json")
    assert summary["complete"] and summary["dataset_sha256"] == manifest["dataset_sha256"]
    assert summary["evaluated_jobs"] == len(score_rows) == 96
    score_rows, pairs, pooled, posthoc = (pd.DataFrame(x) for x in (score_rows, pairs, pooled, posthoc))
    cv = score_rows.query("protocol == 'cv'")
    aggregated = cv.groupby(["percentile", "model"])[list(MEASURES) + ["gain_pp"]].agg(["mean", "std"])
    aggregated.columns = [f"{key}_{'sample_sd' if stat == 'std' else stat}" for key, stat in aggregated.columns]
    aggregated = aggregated.reset_index().merge(pooled, on=["percentile", "model"], validate="one_to_one")
    holdout = score_rows.query("protocol == 'holdout'").copy()
    table_agreement(cv, ev.frame(root / "report/cv_folds.csv"), ["percentile", "model", "fold"], list(MEASURES))
    table_agreement(holdout, ev.frame(root / "report/final_holdout.csv"), ["percentile", "model"], list(MEASURES))
    archive = ev.frame(root / "report/cv_summary.csv")
    table_agreement(aggregated, archive, ["percentile", "model"], [col for col in archive if col.startswith(
        ("pooled_oof_", "accuracy_", "macro_", "micro_", "weighted_"))])
    table_agreement(posthoc, ev.frame(root / "analysis/disjoint_intervals.csv"),
                    ["training_percentile", "length_interval", "protocol", "model"],
                    ["rows", "macro_f1", "accuracy", "delta_macro_f1_pp", "truncation_rate"])
    return {"manifest": manifest, "jobs": score_rows, "supports": pd.DataFrame(supports), "cohorts": pd.DataFrame(cohorts),
            "cv": aggregated, "holdout": holdout, "pairs": pairs, "intervals": posthoc}


def attention_results(ev, main):
    signed = {key: main["plan"][key] for key in ("archive_sha256", "execution_source_sha256")}
    extraction = ev.stage(ev.diag / "extract", signed)
    diagnostic_parity = ev.json(ev.diag / "extract/parity_summary.json")
    assert diagnostic_parity["verified_runs"] == 96
    temp_scope = {**signed, "prior_entropy_stage_sha256": extraction["sha256"]}
    ev.stage(ev.temp / "analysis", temp_scope)
    ev.stage(ev.temp / "report", temp_scope)
    run_record = ev.json(ev.temp / "analysis/run.json")
    assert run_record["baseline_parity_passed"] and run_record["prior_entropy_verified"]

    rows = ev.frame(ev.diag / "extract/entropy_rows.csv", usecols=["task", "protocol", "model", "head", "entropy"],
                    dtype={"head": str})
    entropy = (rows.groupby(["task", "protocol", "model", "head"])["entropy"]
               .agg(rows="count", mean="mean", sample_sd="std").reset_index())
    original_e4 = entropy.query("model == 'E4' and head == 'mean'")
    assert len(original_e4) == 4
    del rows
    heads = ev.frame(ev.diag / "extract/head_pair_rows.csv", usecols=["task", "protocol", "head_left", "head_right",
                                                                    "cosine_similarity", "js_divergence_nats"])
    pairs = (heads.groupby(["task", "protocol", "head_left", "head_right"])
             .agg(rows=("cosine_similarity", "count"), cosine_similarity_mean=("cosine_similarity", "mean"),
                  js_divergence_nats_mean=("js_divergence_nats", "mean")).reset_index())
    del heads
    table_agreement(pairs, ev.frame(ev.diag / "head-diversity/head_pair_summary.csv"),
                    ["task", "protocol", "head_left", "head_right"], ["rows", "cosine_similarity_mean", "js_divergence_nats_mean"])
    parity = ev.frame(ev.temp / "analysis/baseline_parity.csv")
    assert len(parity) == 96 and parity["archive_predictions_match"].all() and parity["archive_macro_f1_match"].all()
    sensitivity = ev.frame(ev.temp / "analysis/sensitivity_by_split.csv", dtype={"condition": str})
    assert len(sensitivity) == 96 * 8 and sensitivity["condition"].nunique() == 8
    baseline = sensitivity.loc[sensitivity["condition"].eq("1.0")].copy()
    assert baseline["changed_vs_tau1"].eq(0).all()
    for row in baseline.itertuples(index=False):
        key = (row.task, row.protocol, row.seed, int(row.fold) if pd.notna(row.fold) else 0)
        assert row.split_sha256 == main["split_hashes"][key]
    table_agreement(_slot(baseline), _slot(main["scores"].query("model != 'E1'")),
                    ["task", "protocol", "seed", "fold", "model"], ["rows", "macro_f1", "micro_f1", "accuracy"])
    base_entropy = (baseline.assign(weighted=baseline["rows"] * baseline["entropy"]).groupby(
        ["task", "protocol", "model"]).agg(rows=("rows", "sum"), weighted=("weighted", "sum")).reset_index())
    base_entropy["mean"] = base_entropy["weighted"] / base_entropy["rows"]
    diagnostic_entropy = entropy.loc[entropy["head"].isin(("single", "mean"))]
    table_agreement(base_entropy, diagnostic_entropy, ["task", "protocol", "model"], ["mean"], tolerance=3e-5)
    cv, paired, final = temperature_report.summaries(sensitivity)
    keys = ["task", "model", "condition"]
    saved = ev.frame(ev.temp / "report/cv_summary.csv", dtype={"condition": str})
    table_agreement(cv, saved, keys, [c for c in cv.select_dtypes(include=np.number)])
    saved = ev.frame(ev.temp / "report/final_holdout_summary.csv", dtype={"condition": str})
    table_agreement(final, saved, keys, ["accuracy", "macro_f1", "entropy", "delta_vs_tau1_pp"])
    return {"entropy": entropy, "head_pairs": pairs, "temp_jobs": sensitivity, "temp_cv": cv,
            "temp_paired": paired, "temp_holdout": final, "parity": parity,
            "scores": ev.frame(ev.temp / "analysis/score_statistics.csv"),
            "norms": ev.frame(ev.temp / "analysis/norm_statistics.csv")}
