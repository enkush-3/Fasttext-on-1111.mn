"""One packed BiLSTM backbone and classifier for both tasks."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.attention import build_pooling
from src.models.fasttext_builder import PAD_IDX


class Classifier(nn.Module):
    def __init__(self, config, model, matrix, classes):
        settings = config["bilstm"]
        if settings["hidden_sizes"] != [300, 150] or not settings["freeze_embedding"] or matrix.shape[1] != 300:
            raise ValueError("Research models require the approved frozen 300-dimensional embedding and [300, 150] encoder")
        super().__init__()
        weights = torch.as_tensor(matrix.copy(), dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True, padding_idx=PAD_IDX)
        self.spatial_dropout_p = float(settings["spatial_dropout"])
        self.spatial_dropout = nn.Dropout1d(self.spatial_dropout_p) if self.spatial_dropout_p else nn.Identity()
        first, hidden = settings["hidden_sizes"]
        self.lstm = nn.LSTM(300, first, bidirectional=True, batch_first=True)
        self.inter_layer_dropout = nn.Dropout(settings["inter_layer_dropout"])
        self.second_lstm = nn.LSTM(2 * first, hidden, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(settings["dropout"])
        dense = settings["dense_dim"]
        self.hidden_head = nn.Sequential(nn.Linear(2 * hidden, dense), nn.ReLU())
        self.classifier = nn.Linear(dense, classes)
        with torch.random.fork_rng(devices=[]):
            self.pooling = build_pooling(model, 2 * self.second_lstm.hidden_size, config["attention"])

    def forward(self, tokens):
        mask = tokens.ne(PAD_IDX)
        embedded = self.embedding(tokens)
        if self.spatial_dropout_p:
            embedded = self.spatial_dropout(embedded.transpose(1, 2)).transpose(1, 2)
        packed = pack_padded_sequence(embedded, mask.sum(dim=1).cpu().clamp_min(1),
                                      batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm(packed)
        packed = packed._replace(data=self.inter_layer_dropout(packed.data))
        packed, _ = self.second_lstm(packed)
        states, _ = pad_packed_sequence(packed, batch_first=True, total_length=tokens.size(1))
        return self.classifier(self.dropout(self.hidden_head(self.pooling(states, mask))))
