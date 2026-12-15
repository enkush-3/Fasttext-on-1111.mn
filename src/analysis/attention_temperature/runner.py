"""Replay sealed evaluations and aggregate temperature diagnostics in memory."""

from dataclasses import dataclass, field
import logging

import numpy as np
import pandas as pd
import torch

from src.analysis.attention_diagnostics.inputs import cache_spec
from src.analysis.attention_diagnostics.output import verify_stage
from src.analysis.attention_diagnostics.weights import HEAD_PAIRS, diversity, entropy, verify_probabilities
from src.analysis.attention_temperature.pooling import BASELINE, TEMPERATURES, condition, sweep_batch
from src.models import fasttext_builder as ft
from src.train import trainer
from src.train.evaluation import report_scores
from src.utils.io import MODELS, file_sha256, fingerprint, read_json

LOGGER = logging.getLogger("research.attention_temperature")
ENTROPY_ATOL = 3e-5
METRICS = ("macro_f1", "micro_f1", "accuracy")
MEASURES = ("entropy", "max_weight", "uniform_tv", "head_cosine", "head_js_nats")
HIST_EDGES = np.r_[-np.inf, -np.geomspace(1e-4, 1000, 29)[::-1], 0, np.geomspace(1e-4, 1000, 29), np.inf]


def reference_seal(root, plan, *, verify_files):
    directory = root / "analysis/attention_diagnostics/v1/extract"
    seal = read_json(directory / "stage.json")
    expected = {"tasks": ["binary", "agency12"], "archive_sha256": plan["archive_sha256"],
                "execution_source_sha256": plan["execution_source_sha256"]}
    if (seal["stage"] != "extract" or any(seal["scope"].get(k) != value for k, value in expected.items())
            or seal["sha256"] != fingerprint({k: v for k, v in seal.items() if k != "sha256"})
            or "entropy_rows.csv" not in seal["files"] or not (directory / "entropy_rows.csv").is_file()):
        raise ValueError("Prior entropy archive does not match the sealed Research evaluation")
    if verify_files:
        verify_stage(directory, seal["scope"])
    return directory / "entropy_rows.csv", seal


def read_prior_entropy(path):
    keys = ["task", "protocol", "seed", "fold", "model"]
    frame = pd.read_csv(path, usecols=[*keys, "row_id", "head", "entropy"],
                        dtype={"row_id": str, "fold": str, "head": str}, keep_default_na=False)
    frame = frame.loc[frame["model"].isin(("E2", "E3", "E4"))]
    return {group: rows.pivot(index="row_id", columns="head", values="entropy")
            for group, rows in frame.groupby(keys, sort=False)}


def baseline_entropy(prior, block, model):
    key = (block.task, block.protocol, block.seed, str(block.fold or ""), model.upper())
    frame = prior[key]
    heads = ["1", "2", "3", "4", "mean"] if model == "e4" else ["single"]
    if (len(frame) != len(block.frame) or set(frame.index) != set(block.frame.index)
            or set(frame.columns) != set(heads)):
        raise ValueError(f"Prior entropy is not aligned on evaluation rows and heads: {key}")
    values = frame.loc[block.frame.index, heads].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"Invalid prior entropy: {key}")
    return values


@dataclass
class Moments:
    count: int = 0
    total: float = 0.0
    sumsq: float = 0.0
    low: float = np.inf
    high: float = -np.inf

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return
        if not np.isfinite(values).all():
            raise ValueError("Invalid score or norm on a valid token")
        self.count += values.size
        self.total += values.sum()
        self.sumsq += np.square(values).sum()
        self.low = min(self.low, float(values.min()))
        self.high = max(self.high, float(values.max()))

    def mean(self):
        return float(self.total / self.count) if self.count else None

    def summary(self, prefix):
        mean = self.mean()
        variance = max(0.0, float(self.sumsq / self.count - mean**2)) if self.count else None
        return {f"{prefix}_count": self.count, f"{prefix}_mean": mean, f"{prefix}_variance": variance,
                f"{prefix}_std": np.sqrt(variance) if variance is not None else None,
                f"{prefix}_min": self.low if self.count else None, f"{prefix}_max": self.high if self.count else None,
                f"{prefix}_range": self.high - self.low if self.count else None}


@dataclass
class ScoreDiagnostics:
    states: Moments = field(default_factory=Moments)
    scores: dict = field(default_factory=dict)
    within_text: dict = field(default_factory=dict)
    hist: dict = field(default_factory=dict)
    keys: dict = field(default_factory=dict)
    query: float | None = None
    projected_query: np.ndarray | None = None

    def add(self, captured):
        mask = captured["mask"]
        self.states.add(captured["state_norm"][mask])
        self.query, self.projected_query = captured["query_norm"], captured["projected_query_norm"]
        n = mask.sum(axis=1)
        for basis in ("raw", "scaled"):
            for head, array in enumerate(captured[basis].transpose(1, 0, 2), 1):
                values = array[mask]
                key = basis, head
                self.scores.setdefault(key, Moments()).add(values)
                clean = np.where(mask, array, 0).astype(np.float64)
                divisor = np.maximum(n, 1)
                variance = (clean**2).sum(axis=1) / divisor - (clean.sum(axis=1) / divisor)**2
                self.within_text.setdefault(key, Moments()).add(np.sqrt(np.maximum(variance[n > 0], 0)))
                histogram = np.histogram(values, bins=HIST_EDGES)[0]
                self.hist[key] = self.hist.get(key, 0) + histogram
        if captured["projected_key_norm"] is not None:
            for head, array in enumerate(captured["projected_key_norm"].transpose(1, 0, 2), 1):
                self.keys.setdefault(head, Moments()).add(array[mask])

    def rows(self, scope):
        scores, histograms, norms = [], [], []
        for (basis, head), moments in self.scores.items():
            scores.append({**scope, "head": head, "score_basis": basis, **moments.summary("score"),
                           **self.within_text[basis, head].summary("within_text_score_std")})
            histograms.extend({**scope, "head": head, "score_basis": basis, "bin": i,
                               "count": int(count)} for i, count in enumerate(self.hist[basis, head]))
        for head in sorted({h for _, h in self.scores}):
            norms.append({**scope, "head": head, "learned_query_l2": self.query,
                          "projected_query_l2": None if self.projected_query is None else self.projected_query[head - 1],
                          **self.states.summary("hidden_l2"), **self.keys.get(head, Moments()).summary("projected_key_l2")})
        return scores, histograms, norms


@dataclass
class Conditions:
    metrics: dict = field(default_factory=dict)
    per_head: dict = field(default_factory=dict)
    per_pair: dict = field(default_factory=dict)
    predictions: list = field(default_factory=list)

    def add(self, logits, weights, mask):
        self.predictions.append(logits.argmax(axis=1))
        values = entropy(weights, mask)
        valid = mask.any(axis=1)
        uniform = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)
        results = {"entropy": values, "max_weight": weights.max(axis=-1),
                   "uniform_tv": np.abs(weights - uniform[:, None]).sum(axis=-1) / 2}
        for name, arr in results.items():
            self.metrics.setdefault(name, Moments()).add(arr[valid])
            for index, head in enumerate(arr[valid].T, 1):
                self.per_head.setdefault((name, index), Moments()).add(head)
        if weights.shape[1] == 4:
            cosine, js = diversity(weights)
            for name, arr in (("head_cosine", cosine), ("head_js_nats", js)):
                self.metrics.setdefault(name, Moments()).add(arr[valid])
                for pair, values_per_pair in zip(HEAD_PAIRS, arr[valid].T):
                    self.per_pair.setdefault((name, pair), Moments()).add(values_per_pair)
        return values


def _model_rows(root, block, model, table, tokens, oov, reference, device, batch_size):
    run = block.runs[model]
    settings = run.settings
    path = run.path / "best_model.pt"
    if file_sha256(path) != run.files[path.name] or oov != run.metrics["test"]["oov"]:
        raise ValueError(f"Checkpoint or OOV identity mismatch: {path}")
    network, epoch = trainer.load(path, settings, model, table, len(block.labels), run.identity, device)
    if epoch != run.metrics["test"]["epoch"]:
        raise ValueError(f"Checkpoint epoch differs from the archived evaluation: {path}")

    lookup = dict(zip(block.labels, range(len(block.labels))))
    truth, base, e1 = (block.frame[key].map(lookup).to_numpy(dtype=int) for key in ("true_label", model, "e1"))
    archived_scores = {k: run.metrics["test"][k] for k in METRICS}
    e1_score = block.runs["e1"].metrics["test"]["macro_f1"]
    conditions = {condition(temperature): Conditions() for temperature in TEMPERATURES}
    diagnostics = ScoreDiagnostics()
    prob_diff = logit_diff = entropy_diff = 0.0
    for start in range(0, len(tokens), batch_size):
        end = min(start + batch_size, len(tokens))
        batch = torch.from_numpy(tokens[start:end]).to(device)
        official, captured, outcomes = sweep_batch(network, model, batch)
        diagnostics.add(captured)
        baseline_logits = outcomes[BASELINE][0]
        logit_diff = max(logit_diff, float(np.max(np.abs(baseline_logits - official))))
        for logits in (official, baseline_logits):
            prob_diff = max(prob_diff, verify_probabilities(logits, block.probabilities[model][start:end]))
        for name, (logits, weights) in outcomes.items():
            ent = conditions[name].add(logits, weights, captured["mask"])
            if name == BASELINE:
                if model == "e4":
                    ent = np.column_stack([ent, ent.mean(axis=1)])
                expected = reference[start:end]
                np.testing.assert_allclose(ent, expected, rtol=0, atol=ENTROPY_ATOL,
                                           err_msg=f"Prior row/head entropy mismatch: {path}")
                entropy_diff = max(entropy_diff, float(np.max(np.abs(ent - expected))))
    scope = {**block.scope(), "model": model.upper(), "split_sha256": run.identity["split_sha256"]}
    folds, heads, pairs = [], [], []
    for temp, accum in conditions.items():
        predicted = np.concatenate(accum.predictions)
        scores, _ = report_scores(truth, predicted, block.labels)
        if temp == BASELINE and (not np.array_equal(predicted, base)
                                 or any(abs(scores[key] - archived_scores[key]) > 1e-12 for key in METRICS)):
            raise ValueError(f"Baseline predictions or metrics disagree with the archive: {path}")
        context = {**scope, "condition": temp}
        folds.append({**context, "rows": len(predicted), **{k: scores[k] for k in METRICS},
                      **{k: accum.metrics[k].mean() if k in accum.metrics else None for k in MEASURES},
                      "delta_vs_tau1_pp": 100 * (scores["macro_f1"] - archived_scores["macro_f1"]),
                      "delta_vs_e1_pp": 100 * (scores["macro_f1"] - e1_score),
                      "changed_vs_tau1": int((predicted != base).sum()), "changed_vs_e1": int((predicted != e1).sum())})
        heads.extend({**context, "head": h, **{name: accum.per_head[name, h].mean()
                                              for name in ("entropy", "max_weight", "uniform_tv")}}
                     for h in sorted({head for _, head in accum.per_head}))
        if model == "e4":
            pairs.extend({**context, "head_left": i + 1, "head_right": j + 1,
                          "cosine_similarity": accum.per_pair["head_cosine", (i, j)].mean(),
                          "js_divergence_nats": accum.per_pair["head_js_nats", (i, j)].mean()} for i, j in HEAD_PAIRS)
    score_rows, hist, norms = diagnostics.rows(scope)
    parity = {**scope, "rows": len(tokens), "epoch": epoch, "original_forward_logits_max_abs_error": logit_diff,
              "archive_softmax_max_abs_error": prob_diff, "prior_row_head_entropy_max_abs_error": entropy_diff,
              "archive_predictions_match": True, "archive_macro_f1_match": True,
              "archive_raw_logits": "not_saved"}
    return {"sensitivity_by_split.csv": folds, "sensitivity_by_head.csv": heads, "e4_head_pairs.csv": pairs,
            "score_statistics.csv": score_rows, "score_histogram.csv": hist, "norm_statistics.csv": norms,
            "baseline_parity.csv": [parity]}


def evaluate(root, blocks, prior, device, batch_size):
    tables = {}
    for block in blocks:
        LOGGER.info("Temperature inference. Task=%s, protocol=%s, seed=%d, fold=%s.",
                    block.task, block.protocol, block.seed, block.fold)
        directory, spec = cache_spec(root, block.runs["e1"])
        vocab, matrix, ngrams, _ = ft.load(directory, spec)
        settings = block.runs["e1"].settings
        tokens, table, oov = ft.prepare_inputs(block.frame["clean_content"], vocab, matrix, ngrams, settings["fasttext"],
                                              settings["bilstm"]["max_len"])
        del matrix, ngrams, vocab
        if not np.array_equal(np.count_nonzero(tokens != ft.PAD_IDX, axis=1), block.frame["model_tokens"]):
            raise ValueError("Evaluation lengths differ from the archived tokenizer")
        for model in MODELS[1:]:
            reference = baseline_entropy(prior, block, model)
            results = _model_rows(root, block, model, table, tokens, oov, reference, device, batch_size)
            for name, rows in results.items():
                tables.setdefault(name, []).extend(rows)
        del table, tokens
    return tables
