"""Validation-only checkpoint selection with no duplicated frozen embedding."""

import logging
from math import isfinite

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.models.fasttext_builder import matrix_hash
from src.train.evaluation import infer, report_scores
from src.models.bilstm import Classifier
from src.utils.io import csv, save_checkpoint, set_seed

LOGGER = logging.getLogger(__name__)

EMBEDDING = "embedding.weight"
CHECKPOINT = "research_frozen_embedding_v1"


class TextDataset(Dataset):
    """Integer token sequences and their integer class labels."""

    def __init__(self, tokens: np.ndarray, labels: np.ndarray) -> None:
        self.tokens = torch.as_tensor(tokens, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tokens[index], self.labels[index]


def _checked_loss(logits, labels, criterion, split: str, epoch: int) -> tuple[torch.Tensor, float]:
    if not torch.isfinite(logits).all():
        raise FloatingPointError(f"Non-finite {split} logits at epoch {epoch}")
    loss = criterion(logits, labels)
    value = loss.item()
    if not isfinite(value):
        raise FloatingPointError(f"Non-finite {split} loss at epoch {epoch}")
    return loss, value


def train(directory, config, model, split, identity, prepared, device):
    settings = config["bilstm"]
    seed = split.identity["seed"]
    set_seed(seed)
    train_ids, val_ids, table, val_oov = prepared
    network = Classifier(config, model, table, len(split.labels)).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    train_labels = split.train["label"].to_numpy(dtype=np.int64)
    val_labels = split.validation["label"].to_numpy(dtype=np.int64)
    loader = DataLoader(TextDataset(train_ids, train_labels), batch_size=settings["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    history, best, best_epoch = [], None, 0
    for epoch in range(1, settings["epochs"] + 1):
        network.train()
        loss_total, predicted = 0.0, []
        for tokens, labels in loader:
            tokens, labels = tokens.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = network(tokens)
            loss, value = _checked_loss(outputs, labels, loss_fn, "train", epoch)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), settings["grad_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            loss_total += value * len(labels)
            predicted.append((labels.cpu().numpy(), outputs.detach().argmax(1).cpu().numpy()))
        train_metrics = report_scores(np.concatenate([x[0] for x in predicted]), np.concatenate([x[1] for x in predicted]), split.labels)[0]
        logits = infer(network, val_ids, settings["batch_size"], device)
        _, val_loss = _checked_loss(torch.from_numpy(logits), torch.from_numpy(val_labels), loss_fn, "val", epoch)
        validation = report_scores(val_labels, logits.argmax(axis=1), split.labels)[0]
        record = {"epoch": epoch, "train_loss": loss_total / len(train_ids), "val_loss": val_loss,
                  **{f"train_{key}": train_metrics[key] for key in ("accuracy", "macro_f1")},
                  **{f"val_{key}": validation[key] for key in ("accuracy", "macro_f1")}}
        history.append(record)
        LOGGER.info("BiLSTM Epoch %d/%d дууслаа. Train loss=%.6f, val loss=%.6f, "
                    "train Accuracy=%.6f, val Accuracy=%.6f, train Macro-F1=%.6f, val Macro-F1=%.6f",
                    epoch, settings["epochs"], record["train_loss"], record["val_loss"],
                    record["train_accuracy"], record["val_accuracy"], record["train_macro_f1"], record["val_macro_f1"])
        if best is None or validation["macro_f1"] > best["macro_f1"]:
            best, best_epoch = validation, epoch
            state = {key: tensor.detach().cpu() for key, tensor in network.state_dict().items() if key != EMBEDDING}
            save_checkpoint(directory / "best_model.pt",
                            {"format": CHECKPOINT, "identity": identity, "epoch": epoch, "state_dict": state})
            LOGGER.info("Шинэ шилдэг checkpoint хадгаллаа. Epoch=%d, val Macro-F1=%.6f",
                        best_epoch, best["macro_f1"])
        if epoch - best_epoch >= settings["patience"]:
            LOGGER.info("Early stopping ажиллалаа. Зогссон Epoch=%d, дараалсан сайжраагүй Epoch=%d",
                        epoch, epoch - best_epoch)
            break
    csv(directory / "history.csv", pd.DataFrame(history))
    LOGGER.info("BiLSTM сургалт дууслаа. Шилдэг Epoch=%d, шилдэг val Macro-F1=%.6f", best_epoch, best["macro_f1"])
    return {**best, "epoch": best_epoch, "oov": val_oov}


def load(path, config, model, matrix, classes, identity, device):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    state = snapshot["state_dict"]
    if (snapshot["format"] != CHECKPOINT or snapshot["identity"] != identity or EMBEDDING in state
            or len(matrix) < identity["vocab_size"]
            or matrix_hash(matrix[:identity["vocab_size"]]) != identity["embedding_sha256"]):
        raise ValueError("Research checkpoint identity or frozen embedding fingerprint mismatch")
    network = Classifier(config, model, matrix, classes)
    network.load_state_dict({**state, EMBEDDING: network.embedding.weight.detach()}, strict=True)
    return network.to(device).eval(), snapshot["epoch"]
