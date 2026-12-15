"""Inference-only score scaling with one encoder pass per batch."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch.nn import functional as F

from src.analysis.attention_diagnostics.weights import LOGIT_ATOL, LOGIT_RTOL, validate_weights
from src.models.fasttext_builder import PAD_IDX

TEMPERATURES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, None)
BASELINE = "1.0"


def condition(temperature):
    return "uniform" if temperature is None else str(temperature)


@dataclass(frozen=True)
class Attention:
    mask: torch.Tensor
    raw: torch.Tensor
    scaled: torch.Tensor
    values: torch.Tensor
    output_projection: torch.nn.Module | None
    query_norm: torch.Tensor | None = None
    projected_query_norm: torch.Tensor | None = None
    projected_key_norm: torch.Tensor | None = None


def projections(pool, model, states, mask):
    """Extract pre-scale scores, preserve the archived value and output transforms."""
    if model == "e2":
        raw = pool.score(pool.projection(states).tanh()).transpose(1, 2)
        return Attention(mask, raw, raw, states[:, None], None)
    query_norm = torch.linalg.vector_norm(pool.query)
    if model == "e3":
        raw = (states @ pool.query).unsqueeze(1)
        return Attention(mask, raw, raw / sqrt(states.shape[-1]), states[:, None], None, query_norm)
    if model != "e4":
        raise ValueError(f"Unsupported attention model: {model}")
    mha = pool.attention
    if (mha.num_heads != 4 or mha.in_proj_weight is None or not mha.batch_first or mha.add_zero_attn
            or mha.bias_k is not None or mha.bias_v is not None or mha.dropout != 0):
        raise ValueError("Unexpected archived E4 attention configuration")
    wq, wk, wv = mha.in_proj_weight.chunk(3)
    bq, bk, bv = mha.in_proj_bias.chunk(3) if mha.in_proj_bias is not None else (None, None, None)
    heads, width = mha.num_heads, mha.head_dim
    query = F.linear(pool.query[0, 0], wq, bq).reshape(heads, width)
    keys = F.linear(states, wk, bk).unflatten(-1, (heads, width)).transpose(1, 2)
    values = F.linear(states, wv, bv).unflatten(-1, (heads, width)).transpose(1, 2)
    raw = torch.einsum("hd,bhtd->bht", query, keys)
    return Attention(mask, raw, raw / sqrt(width), values, mha.out_proj, query_norm,
                     torch.linalg.vector_norm(query, dim=-1), torch.linalg.vector_norm(keys, dim=-1))


def _normalize(scores, mask, temperature):
    if temperature is None:
        return mask.to(scores.dtype).expand_as(scores) / mask.sum(dim=-1, keepdim=True).clamp_min(1)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Attention temperature must be positive and finite")
    # A finite row is required for softmax even when every key is masked.
    scaled = (scores / temperature).masked_fill(~mask, -torch.inf)
    scaled = torch.where(mask.any(dim=-1, keepdim=True), scaled, 0.0)
    return scaled.softmax(dim=-1).masked_fill(~mask, 0.0)


def apply(attention, temperature):
    mask = attention.mask[:, None, :]
    weights = _normalize(attention.scaled, mask, temperature)
    values = attention.values.masked_fill(~mask.unsqueeze(-1), 0.0)
    pooled = torch.einsum("bht,bhtd->bhd", weights, values).flatten(1)
    if attention.output_projection is not None:
        pooled = attention.output_projection(pooled)
    return pooled.masked_fill(~attention.mask.any(dim=1, keepdim=True), 0.0), weights


@torch.inference_mode()
def sweep_batch(network, model, tokens, temperatures=TEMPERATURES):
    """Capture states from the real checkpoint forward; never rerun the encoder."""
    if network.training:
        raise ValueError("Temperature sensitivity requires model.eval()")
    captures = []
    handle = network.pooling.register_forward_pre_hook(lambda _, args: captures.append(args))
    try:
        official = network(tokens)
    finally:
        handle.remove()
    (states, mask), = captures
    if not torch.equal(mask, tokens.ne(PAD_IDX)):
        raise ValueError("Encoder and pooling padding masks differ")
    attention = projections(network.pooling, model, states, mask)
    active = mask.cpu().numpy()
    outcomes = {}
    for temperature in temperatures:
        pooled, weights = apply(attention, temperature)
        logits = network.classifier(network.dropout(network.hidden_head(pooled)))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite temperature logits")
        if temperature == 1.0:
            torch.testing.assert_close(logits, official, atol=LOGIT_ATOL, rtol=LOGIT_RTOL)
        probabilities = weights.cpu().numpy()
        validate_weights(probabilities, active)
        outcomes[condition(temperature)] = logits.cpu().numpy(), probabilities
    diagnostics = {"mask": active, "raw": attention.raw.cpu().numpy(), "scaled": attention.scaled.cpu().numpy(),
                   "state_norm": torch.linalg.vector_norm(states, dim=-1).cpu().numpy(),
                   "query_norm": None if attention.query_norm is None else attention.query_norm.item(),
                   "projected_query_norm": (None if attention.projected_query_norm is None
                                            else attention.projected_query_norm.cpu().numpy()),
                   "projected_key_norm": (None if attention.projected_key_norm is None
                                          else attention.projected_key_norm.cpu().numpy())}
    return official.cpu().numpy(), diagnostics, outcomes
