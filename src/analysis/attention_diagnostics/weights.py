"""Read-only checkpoint inference, compact scalar diagnostics, and anonymized examples."""

from contextlib import ExitStack
from csv import DictWriter
from itertools import combinations
import logging

import numpy as np
import torch

from src.analysis.attention_diagnostics.inputs import cache_spec
from src.models import fasttext_builder as ft
from src.train import trainer
from src.utils.io import MODELS, csv, file_sha256, fingerprint
import pandas as pd

LOGGER = logging.getLogger("research.attention_diagnostics")
EXAMPLE_SEED = 42
PROB_ATOL, PROB_RTOL = 3e-5, 4e-4
LOGIT_ATOL, LOGIT_RTOL = 2e-5, 2e-4
WEIGHT_TOL = 5e-6
HEAD_PAIRS = tuple(combinations(range(4), 2))
ROW_FIELDS = ("task", "protocol", "seed", "fold", "row_id", "clean_tokens", "model_tokens", "length_group", "correct")


def _weights(pooling, model, states, mask):
    if model == "e2":
        scores = pooling.score(pooling.projection(states).tanh()).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = pooling.dropout(scores.softmax(dim=-1).masked_fill(~mask, 0))
        value = torch.bmm(weights.unsqueeze(1), states).squeeze(1)
    else:
        value, weights = pooling(states, mask, return_weights=True)
        if model == "e3":
            reference = torch.bmm(weights.unsqueeze(1), states).squeeze(1)
            torch.testing.assert_close(value, reference, rtol=LOGIT_RTOL, atol=LOGIT_ATOL)
        else:
            return value, weights.squeeze(2)
    return value, weights.unsqueeze(1)


def validate_weights(weights, mask):
    if (weights.ndim != 3 or mask.shape != (weights.shape[0], weights.shape[-1])
            or mask.dtype != np.bool_ or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Invalid shape, padding mask, or non-finite/negative attention weights")
    if np.count_nonzero(weights * (~mask[:, None, :])):
        raise ValueError("Attention assigned weight to padding")
    expected = np.broadcast_to(mask.any(axis=-1)[:, None], weights.shape[:2])
    np.testing.assert_allclose(weights.sum(axis=-1), expected, rtol=0, atol=WEIGHT_TOL)


@torch.inference_mode()
def instrumented_forward(network, model, tokens):
    """Use the real forward pass, then reconstruct logits from the extracted pooling result."""
    if network.training:
        raise ValueError("Attention diagnostics require model.eval()")
    captures = []

    def hook(_, args):
        captures.append(args)

    handle = network.pooling.register_forward_pre_hook(hook)
    try:
        logits = network(tokens)
    finally:
        handle.remove()
    (states, mask), = captures
    if not torch.equal(mask, tokens.ne(ft.PAD_IDX)):
        raise ValueError("Pooling mask differs from the encoder padding mask")
    pooled, weights = _weights(network.pooling, model, states, mask)
    reconstructed = network.classifier(network.dropout(network.hidden_head(pooled)))
    if not torch.isfinite(logits).all() or not torch.isfinite(reconstructed).all():
        raise FloatingPointError("Non-finite diagnostic logits")
    torch.testing.assert_close(reconstructed, logits, rtol=LOGIT_RTOL, atol=LOGIT_ATOL)
    arrays = weights.cpu().numpy(), mask.cpu().numpy()
    validate_weights(*arrays)
    return logits.cpu().numpy(), *arrays, float((logits - reconstructed).abs().max())


def verify_probabilities(logits, archived):
    actual = torch.from_numpy(logits).softmax(dim=1).numpy()
    np.testing.assert_allclose(actual, archived, rtol=PROB_RTOL, atol=PROB_ATOL)
    if not np.array_equal(actual.argmax(axis=1), archived.argmax(axis=1)):
        raise ValueError("Restored checkpoint predicted a different label")
    return float(np.max(np.abs(actual - archived)))


def _term(p, q):
    # Zero probability contributes zero to both entropy and KL terms.
    return p * (np.log(np.where(p > 0, p, 1.0)) - np.log(np.where(q > 0, q, 1.0)))


def entropy(weights, mask):
    """Normalized entropy, zero for one valid token and missing for all padding."""
    p = weights.astype(np.float64)
    length = mask.sum(axis=-1)[:, None]
    denominator = np.log(np.maximum(length, 2))
    result = np.clip(-_term(p, np.ones_like(p)).sum(axis=-1) / denominator, 0, 1)
    return np.where(length == 0, np.nan, np.where(length == 1, 0, result))


def diversity(weights):
    """Six head pairs per document, cosine similarity and JS divergence in nats."""
    if weights.ndim != 3 or weights.shape[1] != 4:
        raise ValueError("Head diversity requires exactly four heads")
    p = weights[:, [i for i, _ in HEAD_PAIRS]].astype(np.float64)
    q = weights[:, [j for _, j in HEAD_PAIRS]].astype(np.float64)
    norm = np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1)
    similarity = np.divide((p * q).sum(axis=-1), norm, out=np.full_like(norm, np.nan), where=norm > 0)
    middle = (p + q) / 2
    js = ((_term(p, middle) + _term(q, middle)) / 2).sum(axis=-1)
    return np.clip(similarity, 0, 1), np.where(norm > 0, np.clip(js, 0, np.log(2)), np.nan)


def select_examples(blocks):
    """One example per task/protocol/model/length/correctness stratum by seeded SHA-256 rank."""
    winners = {}
    for block in blocks:
        for model in MODELS[1:]:
            keys = block.frame.index
            correctness = block.frame[model].eq(block.frame["true_label"])
            for index, (row_id, group, correct) in enumerate(zip(keys, block.frame["length_group"], correctness)):
                stratum = block.task, block.protocol, model, group, bool(correct)
                rank = fingerprint([EXAMPLE_SEED, *stratum, block.seed, block.fold, row_id])
                if stratum not in winners or rank < winners[stratum][0]:
                    winners[stratum] = (rank, block.seed, block.fold, index)
    return {(task, protocol, seed, fold, model, index): rank[:16]
            for (task, protocol, model, _, _), (rank, seed, fold, index) in winners.items()}


def _row_context(block, model):
    frame = block.frame[["clean_tokens", "model_tokens", "length_group"]].copy()
    return frame.assign(correct=block.frame[model].eq(block.frame["true_label"])).reset_index().to_dict("records")


def _example(rows, samples, block, model, context, position, values, mask):
    example = samples.get((block.task, block.protocol, block.seed, block.fold, model, position))
    if example is None:
        return
    # Positions only, with no raw/clean token strings or reversible vocabulary IDs.
    fields = {key: value for key, value in context.items() if key != "row_id"}
    for head, series in enumerate(values[:, mask], 1):
        rows.extend({**fields, "example_id": example, "model": model.upper(), "head": head, "position": pos,
                     "weight": float(weight)} for pos, weight in enumerate(series, 1))


def extract(stage, root, blocks, device, batch_size):
    """Read one FastText cache and load one neural checkpoint at a time."""
    selected = select_examples(blocks)
    examples, checks = [], []
    with ExitStack() as stack:
        def writer(name, fields):
            stream = stack.enter_context((stage / name).open("w", encoding="utf-8", newline=""))
            table = DictWriter(stream, fieldnames=fields)
            table.writeheader()
            return table

        ent = writer("entropy_rows.csv", (*ROW_FIELDS, "model", "head", "entropy"))
        pair = writer("head_pair_rows.csv", (*ROW_FIELDS, "head_left", "head_right", "cosine_similarity", "js_divergence_nats"))
        for current, block in enumerate(blocks, 1):
            LOGGER.info("Attention split %d/%d. Task=%s, protocol=%s, seed=%d, fold=%s.",
                        current, len(blocks), block.task, block.protocol, block.seed, block.fold)
            directory, spec = cache_spec(root, block.runs["e1"])
            vocab, matrix, ngrams, _ = ft.load(directory, spec)
            settings = block.runs["e1"].settings
            limit = settings["bilstm"]["max_len"]
            tokens, table, oov = ft.prepare_inputs(block.frame["clean_content"], vocab, matrix, ngrams,
                                                  settings["fasttext"], limit)
            del matrix, ngrams, vocab
            if not np.array_equal(np.count_nonzero(tokens != ft.PAD_IDX, axis=1), block.frame["model_tokens"]):
                raise ValueError("Diagnostic token lengths disagree with the approved tokenizer")
            scope = block.scope()
            for row in _row_context(block, "e1"):
                ent.writerow({**scope, **row, "model": "E1", "head": "uniform",
                              "entropy": float(row["model_tokens"] > 1) if row["model_tokens"] else None})
            for model in MODELS[1:]:
                run = block.runs[model]
                path = run.path / "best_model.pt"
                if file_sha256(path) != run.files[path.name] or oov != run.metrics["test"]["oov"]:
                    raise ValueError(f"Checkpoint hash or reconstructed OOV statistics mismatch: {path}")
                network, epoch = trainer.load(path, run.settings, model, table, len(block.labels), run.identity, device)
                if epoch != run.metrics["test"]["epoch"]:
                    raise ValueError("Checkpoint epoch differs from the archived evaluation")
                context = _row_context(block, model)
                max_p_err = max_l_err = 0.0
                for offset in range(0, len(tokens), batch_size):
                    batch = torch.from_numpy(tokens[offset:offset + batch_size]).to(device)
                    logits, values, mask, logit_error = instrumented_forward(network, model, batch)
                    prob_error = verify_probabilities(logits, block.probabilities[model][offset:offset + len(batch)])
                    max_p_err, max_l_err = max(max_p_err, prob_error), max(max_l_err, logit_error)
                    entropies = entropy(values, mask)
                    cos, js = diversity(values) if model == "e4" else (None, None)
                    for index, head_entropy in enumerate(entropies):
                        row = {**scope, **context[offset + index]}
                        ent.writerow({**row, "model": model.upper(), "head": "mean" if model == "e4" else "single",
                                      "entropy": float(head_entropy.mean())})
                        if model == "e4":
                            ent.writerows({**row, "model": "E4", "head": h, "entropy": float(value)}
                                          for h, value in enumerate(head_entropy, 1))
                            pair.writerows({**row, "head_left": h + 1, "head_right": j + 1,
                                            "cosine_similarity": cos[index, k], "js_divergence_nats": js[index, k]}
                                           for k, (h, j) in enumerate(HEAD_PAIRS))
                        _example(examples, selected, block, model, row, offset + index, values[index], mask[index])
                checks.append({**scope, "model": model.upper(), "rows": len(tokens), "epoch": epoch,
                               "archive_logits": "not_saved", "restored_forward_vs_diagnostic_logits_max_abs": max_l_err,
                               "archived_probability_max_abs": max_p_err, "predicted_label_match": True,
                               "padding_weight_zero": True, "valid_weight_sum_checked": True,
                               "split_sha256": run.identity["split_sha256"], "embedding_sha256": run.identity["embedding_sha256"]})
                del network
            del tokens, table
    csv(stage / "parity.csv", pd.DataFrame(checks))
    csv(stage / "example_weights.csv", pd.DataFrame(examples))
    return examples, {"verified_runs": len(checks), "sampled_examples": len(selected),
                      "max_archived_probability_error": max(row["archived_probability_max_abs"] for row in checks),
                      "max_logit_error": max(row["restored_forward_vs_diagnostic_logits_max_abs"] for row in checks)}
