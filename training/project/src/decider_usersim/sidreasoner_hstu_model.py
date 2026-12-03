# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 the local experiment authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense ICML'24 HSTU adapted to the unchanged ten-item author histories.

The source is Meta's research SequentialTransductionUnitJagged, commit
9e3d3103af3bd17416cb0c4fbe6c4d98948877ce.  The block retains its UVQK/SiLU
projection, *non-softmax* SiLU attention, output normalization, U gate and
residual.  Dense masking replaces FBGEMM jagged packing, not the architecture.
The original positional-only bias is used: these data have no timestamps.

The retriever accepts item IDs 1..n_items and PAD=0; all score columns refer
to real items, in order, and no history item is removed.  A common experiment
driver supplies one full-catalog CE target per author train row instead of
the source recipe's sampled-softmax/prefix supervision.  Source provenance
and every adaptation are documented in docs/sidreasoner_hstu_20261020.md.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RelativePositionalBias(nn.Module):
    """Meta's relative position table, indexed as key - query + M - 1.

    Logical valid-item positions make it independent of where PADs are put.
    One table is shared across heads, as in the research implementation.
    """

    def __init__(self, max_length: int):
        super().__init__()
        self.max_length = max_length
        self.weight = nn.Parameter(torch.empty(2 * max_length - 1))
        nn.init.normal_(self.weight, mean=0, std=.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        indices = positions.unsqueeze(1) - positions.unsqueeze(2) + self.max_length - 1
        return self.weight[indices]


class HSTUDenseBlock(nn.Module):
    """The official research HSTU ``uvqk, silu, rel_bias, concat_ua=False``.

    E = embedding_dim, H = num_heads, dv = dqk = E/H in this experiment.
    The official attention divisor is the configured padded sequence width M,
    not sqrt(dqk), a softmax denominator, or a per-example history length.
    """

    def __init__(self, hidden_dim: int, num_heads: int, max_length: int,
                 dropout: float, *, eps: float = 1e-6):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError('hidden_dim must be positive and divisible by num_heads')
        if max_length <= 0 or not 0 <= dropout < 1:
            raise ValueError('Invalid HSTU length/dropout')
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.max_length = max_length
        self.dropout = dropout
        self.eps = eps
        # Preserve the source matrix orientation and bias-free UVQK projection.
        self.uvqk = nn.Parameter(torch.empty(hidden_dim, 4 * hidden_dim))
        nn.init.normal_(self.uvqk, mean=0, std=.02)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        nn.init.xavier_uniform_(self.output.weight)
        self.relative_bias = RelativePositionalBias(max_length)

    def attention_weights(self, q: torch.Tensor, k: torch.Tensor,
                          valid: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch, length, _ = q.shape
        q = q.reshape(batch, length, self.num_heads, self.head_dim)
        k = k.reshape(batch, length, self.num_heads, self.head_dim)
        logits = torch.einsum('bnhd,bmhd->bhnm', q, k)
        logits = logits + self.relative_bias(positions).unsqueeze(1)
        weights = F.silu(logits) / self.max_length
        causal = positions.unsqueeze(2) >= positions.unsqueeze(1)
        mask = valid.unsqueeze(2) & valid.unsqueeze(1) & causal
        return weights * mask.unsqueeze(1).to(weights.dtype)

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                positions: torch.Tensor | None = None) -> torch.Tensor:
        if positions is None:
            positions = (valid.long().cumsum(1) - 1).clamp_min(0)
        mask = valid.unsqueeze(-1)
        x = x.masked_fill(~mask, 0)
        normalized = F.layer_norm(x, (self.hidden_dim,), eps=self.eps)
        u, v, q, k = F.silu(normalized @ self.uvqk).chunk(4, dim=-1)
        weights = self.attention_weights(q, k, valid, positions)
        batch, length, _ = x.shape
        v = v.reshape(batch, length, self.num_heads, self.head_dim)
        attended = torch.einsum('bhnm,bmhd->bnhd', weights, v)
        attended = attended.reshape(batch, length, self.hidden_dim)
        normalized_attention = F.layer_norm(attended, (self.hidden_dim,), eps=self.eps)
        gated = u * normalized_attention
        update = self.output(F.dropout(gated, self.dropout, training=self.training))
        # Jagged source only stores real rows; zero PADs after biased output too.
        return (x + update).masked_fill(~mask, 0)


class HSTURetriever(nn.Module):
    """Item-exact HSTU full-catalog retriever with the shared campaign API."""

    def __init__(self, n_items: int, hidden_dim: int = 128, num_layers: int = 2,
                 num_heads: int = 2, max_length: int = 10, dropout: float = .2):
        super().__init__()
        if n_items <= 0 or hidden_dim <= 0 or num_layers <= 0:
            raise ValueError('HSTU dimensions must be positive')
        if num_heads <= 0 or hidden_dim % num_heads or max_length <= 0:
            raise ValueError('Invalid HSTU heads/sequence length')
        if not 0 <= dropout < 1:
            raise ValueError('HSTU dropout must be in [0,1)')
        self.n_items = n_items
        self.hidden_dim = hidden_dim
        self.max_length = max_length
        self.temperature = .05  # Official ML-1M research config.
        self.eps = 1e-6
        self.item_embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(HSTUDenseBlock(hidden_dim, num_heads, max_length, dropout)
                                    for _ in range(num_layers))
        nn.init.normal_(self.item_embedding.weight, std=.02)
        # Same variance as the source input preprocessor, with bounded tails.
        position_std = math.sqrt(1.0 / hidden_dim)
        nn.init.trunc_normal_(self.position_embedding.weight, mean=0,
                              std=position_std, a=-2 * position_std, b=2 * position_std)
        self.enforce_padding_zero_()

    @torch.no_grad()
    def enforce_padding_zero_(self):
        self.item_embedding.weight[0].zero_()
        return self

    def encode_sequence(self, histories: torch.Tensor) -> torch.Tensor:
        """Return [B,L,D] states, causally encoded and exactly zero at PAD."""
        if histories.ndim != 2 or histories.shape[1] == 0 or histories.shape[1] > self.max_length:
            raise ValueError('HSTU histories must be [B,L] with 1 <= L <= max_length')
        if histories.dtype not in (torch.int32, torch.int64):
            raise ValueError('HSTU item IDs must be integer tensors')
        if histories.numel() and (bool((histories < 0).any()) or bool((histories > self.n_items).any())):
            raise ValueError('HSTU item ID outside [0,n_items]')
        valid = histories.ne(0)
        if not bool(valid.any(1).all()):
            raise ValueError('HSTU requires at least one history item per row')
        # This is the source's ordinal position after jagged packing.  Left PAD
        # adds no position and varying caller tensor widths do not change /M.
        positions = (valid.long().cumsum(1) - 1).clamp_min(0)
        x = self.item_embedding(histories) * math.sqrt(self.hidden_dim)
        x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x).masked_fill(~valid.unsqueeze(-1), 0)
        for layer in self.layers:
            x = layer(x, valid, positions)
        return x

    def score_all(self, histories: torch.Tensor,
                  user_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Return logits [B,n_items] using only history, never target/GT IDs.

        The user argument is accepted for the campaign API; no user embedding
        is fitted. Source ML-1M settings use L2-normalized user/item embeddings
        and temperature .05. The common driver changes sampled CE to exact CE.
        """
        del user_ids
        sequence = self.encode_sequence(histories)
        indices = torch.arange(histories.shape[1], device=histories.device).unsqueeze(0)
        last = indices.masked_fill(histories.eq(0), -1).max(1).values
        user = sequence[torch.arange(histories.shape[0], device=histories.device), last]
        user = F.normalize(user, dim=-1, eps=self.eps)
        items = F.normalize(self.item_embedding.weight[1:], dim=-1, eps=self.eps)
        return (user @ items.T) / self.temperature

    def forward(self, histories: torch.Tensor,
                user_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.score_all(histories, user_ids)
