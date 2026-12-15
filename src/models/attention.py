"""Four pooling choices. E3/E4 retain the verified A12 E5/E6 implementations."""

from math import sqrt

import torch
from torch import nn




class MaskedMean(nn.Module):
    def forward(self, states, mask):
        return states.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1).unsqueeze(-1)


class AdditiveAttention(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.projection = nn.Linear(width, hidden)
        self.score = nn.Linear(hidden, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, mask):
        scores = self.score(self.projection(states).tanh()).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = self.dropout(scores.softmax(dim=1).masked_fill(~mask, 0))
        return torch.bmm(weights.unsqueeze(1), states).squeeze(1)


WIDTH = 300

HEADS = 4

QUERY_STD = 1 / sqrt(WIDTH)

class DotProductPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.empty(WIDTH))
        nn.init.normal_(self.query, std=QUERY_STD)

    def forward(self, states, mask, *, return_weights=False):
        # Skip rows with no valid keys to keep all-padding behavior independent of the SDPA backend.
        nonempty = mask.any(dim=1)
        if nonempty.all():
            pooled = self._attend(states, mask)
        else:
            pooled = states.new_zeros((states.shape[0], WIDTH))
            if nonempty.any():
                pooled[nonempty] = self._attend(states[nonempty], mask[nonempty])
        if not return_weights:
            return pooled

        scores = (states @ self.query) / sqrt(WIDTH)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(~mask, 0.0)
        return pooled, weights

    def _attend(self, states, mask):
        query = self.query.expand(states.shape[0], 1, -1)
        pooled = torch.nn.functional.scaled_dot_product_attention(
            query, states, states, attn_mask=mask.unsqueeze(1), dropout_p=0.0, scale=1 / sqrt(WIDTH),
        )
        return pooled.squeeze(1)

class MultiheadQueryPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, WIDTH))
        nn.init.normal_(self.query, std=QUERY_STD)
        self.attention = nn.MultiheadAttention(WIDTH, HEADS, dropout=0.0, batch_first=True)

    def forward(self, states, mask, *, return_weights=False):
        # Skip rows with no valid keys so softmax never operates on an all-masked row.
        nonempty = mask.any(dim=1)
        if nonempty.all():
            pooled, weights = self._attend(states, mask, return_weights)
        else:
            pooled = states.new_zeros((states.shape[0], WIDTH))
            weights = states.new_zeros((states.shape[0], HEADS, 1, states.shape[1])) if return_weights else None
            if nonempty.any():
                values, valid_weights = self._attend(states[nonempty], mask[nonempty], return_weights)
                pooled[nonempty] = values
                if return_weights:
                    weights[nonempty] = valid_weights
        return (pooled, weights) if return_weights else pooled

    def _attend(self, states, mask, return_weights):
        query = self.query.expand(states.shape[0], -1, -1)
        pooled, weights = self.attention(query, states, states, key_padding_mask=~mask,
                                         need_weights=return_weights, average_attn_weights=False)
        return pooled.squeeze(1), weights


def build_pooling(model, width, settings):
    if (width, settings["additive_dim"], settings["query_dim"], settings["projection_dim"], settings["heads"],
        settings["dropout"]) != (300, 300, 300, 300, 4, 0.0):
        raise ValueError("The verified pooling configurations require widths 300, four E4 heads and zero attention dropout")
    if model == "e2":
        return AdditiveAttention(width, settings["additive_dim"], settings["dropout"])
    return {"e1": MaskedMean, "e3": DotProductPooling, "e4": MultiheadQueryPooling}[model]()
