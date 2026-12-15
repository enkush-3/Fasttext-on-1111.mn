"""Inference and the minimal paired metric outputs for a verified test split."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch

from src.models.fasttext_builder import prepare_inputs
from src.utils.io import csv


def infer(model, tokens, batch_size, device):
    model.eval()
    with torch.inference_mode():
        batches = [model(torch.from_numpy(tokens[start:start + batch_size]).to(device)).cpu().numpy()
                   for start in range(0, len(tokens), batch_size)]
    result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite evaluation logits")
    return result


def report_scores(true, predicted, names):
    ids = list(range(len(names)))
    scores = {"accuracy": float(accuracy_score(true, predicted))}
    for average in ("micro", "macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(true, predicted, labels=ids, average=average, zero_division=0)
        scores.update({f"{average}_precision": float(p), f"{average}_recall": float(r), f"{average}_f1": float(f)})
    p, r, f, support = precision_recall_fscore_support(true, predicted, labels=ids, average=None, zero_division=0)
    classes = pd.DataFrame({"label": names, "precision": p, "recall": r, "f1": f, "support": support})
    return scores, classes


def evaluate(directory, split, config, model, identity, cache, device):
    from src.train.trainer import load

    frame = split.test
    vocab, matrix, weights, _ = cache
    settings = config["bilstm"]
    tokens, table, oov = prepare_inputs(frame["clean_content"], vocab, matrix, weights,
                                        config["fasttext"], settings["max_len"])
    network, epoch = load(directory / "best_model.pt", config, model, table, len(split.labels), identity, device)
    logits = infer(network, tokens, settings["batch_size"], device)
    predicted = logits.argmax(axis=1)
    true = frame["label"].to_numpy(dtype=np.int64)
    scores, classes = report_scores(true, predicted, split.labels)
    probabilities = torch.from_numpy(logits).softmax(dim=1).numpy()
    predictions = frame[["row_id", "text_hash", "year", "label_name"]].rename(columns={"label_name": "true_label"})
    for index, name in enumerate(split.labels):
        predictions = predictions.assign(**{f"probability_{name}": probabilities[:, index]})
    predictions = predictions.assign(predicted_label=[split.labels[i] for i in predicted], is_correct=true == predicted)
    confusion = pd.DataFrame(confusion_matrix(true, predicted, labels=range(len(split.labels))), columns=split.labels)
    confusion.insert(0, "true_label", split.labels)
    csv(directory / "predictions.csv", predictions)
    csv(directory / "class_metrics.csv", classes)
    csv(directory / "confusion_matrix.csv", confusion)
    return {**scores, "epoch": epoch, "oov": oov}
