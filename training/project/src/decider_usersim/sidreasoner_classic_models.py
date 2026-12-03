"""Caser and GRU4Rec architectures under a common final-target CE protocol.

Read-only reference commits/licenses are recorded under
vendor/sidreasoner_multi_retriever_20261020. This is an author-split adaptation,
not a reproduction of the original sampled-loss/session-parallel experiments.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _validate(n_items, hidden_dim, max_length, dropout):
    if n_items <= 0 or hidden_dim <= 0 or max_length <= 0 or not 0 <= dropout < 1:
        raise ValueError('Invalid sequential recommender dimensions')


class CaserRetriever(nn.Module):
    """Caser horizontal filters of all heights plus full-height vertical filters.

    User IDs must be built from train only. Index 0 is an always-zero unknown
    user, so validation/test-only identities cannot create fitted parameters.
    """
    def __init__(self, n_items, n_users=0, hidden_dim=128, num_layers=2,
                 num_heads=2, max_length=10, dropout=.2,
                 horizontal_filters=16, vertical_filters=4):
        super().__init__(); _validate(n_items, hidden_dim, max_length, dropout)
        self.n_items = n_items; self.max_length = max_length
        self.item_embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.user_embedding = nn.Embedding(n_users + 1, hidden_dim, padding_idx=0)
        self.horizontal = nn.ModuleList(nn.Conv2d(1, horizontal_filters, (height, hidden_dim))
                                       for height in range(1, max_length + 1))
        self.vertical = nn.Conv2d(1, vertical_filters, (max_length, 1))
        self.projection = nn.Linear(horizontal_filters * max_length + vertical_filters * hidden_dim,
                                    hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_weight = nn.Parameter(torch.empty(n_items, hidden_dim * 2))
        self.output_bias = nn.Parameter(torch.zeros(n_items))
        nn.init.normal_(self.item_embedding.weight, std=1. / hidden_dim)
        nn.init.normal_(self.user_embedding.weight, std=1. / hidden_dim)
        nn.init.normal_(self.output_weight, std=1. / (2 * hidden_dim))
        self.enforce_padding_zero_()

    def score_all(self, histories, user_ids=None):
        if histories.ndim != 2 or histories.shape[1] != self.max_length:
            raise ValueError('Caser requires fixed left-padded author history')
        if user_ids is None:
            user_ids = histories.new_zeros(histories.shape[0])
        embedded = self.item_embedding(histories).unsqueeze(1)
        horizontal = [F.relu(conv(embedded).squeeze(3)).amax(dim=2)
                      for conv in self.horizontal]
        vertical = self.vertical(embedded).flatten(1)
        features = self.dropout(torch.cat([vertical, *horizontal], dim=1))
        encoded = F.relu(self.projection(features))
        combined = torch.cat([encoded, self.user_embedding(user_ids)], dim=1)
        return F.linear(combined, self.output_weight, self.output_bias)

    @torch.no_grad()
    def enforce_padding_zero_(self):
        self.item_embedding.weight[0].zero_()
        self.user_embedding.weight[0].zero_()


class GRU4RecRetriever(nn.Module):
    """Two-layer GRU with constrained input/output embeddings and item bias.

    The official GRU4Rec constrained-embedding architecture is retained. The
    training objective here is full-catalog CE at each author row's final target;
    hidden states are reset per row rather than shared across overlapping rows.
    Leading PAD steps do not update either recurrent layer.
    """
    def __init__(self, n_items, hidden_dim=128, num_layers=2, num_heads=2,
                 max_length=10, dropout=.2):
        super().__init__(); _validate(n_items, hidden_dim, max_length, dropout)
        if num_layers < 1:
            raise ValueError('GRU4Rec requires recurrent layers')
        self.n_items = n_items; self.hidden_dim = hidden_dim; self.max_length = max_length
        self.item_embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.cells = nn.ModuleList(nn.GRUCell(hidden_dim, hidden_dim)
                                   for _ in range(num_layers))
        self.embed_dropout = nn.Dropout(dropout)
        self.hidden_dropout = nn.ModuleList(nn.Dropout(dropout) for _ in range(num_layers))
        self.output_bias = nn.Parameter(torch.zeros(n_items))
        nn.init.xavier_uniform_(self.item_embedding.weight)
        for cell in self.cells:
            nn.init.xavier_uniform_(cell.weight_ih)
            nn.init.xavier_uniform_(cell.weight_hh)
            nn.init.zeros_(cell.bias_ih); nn.init.zeros_(cell.bias_hh)
        self.enforce_padding_zero_()

    def encode(self, histories):
        if histories.ndim != 2 or histories.shape[1] != self.max_length:
            raise ValueError('GRU4Rec requires fixed left-padded author history')
        states = [self.item_embedding.weight.new_zeros(histories.shape[0], self.hidden_dim)
                  for _ in self.cells]
        embedded = self.embed_dropout(self.item_embedding(histories))
        for position in range(histories.shape[1]):
            present = histories[:, position].ne(0).unsqueeze(1)
            value = embedded[:, position]
            for layer, (cell, dropout) in enumerate(zip(self.cells, self.hidden_dropout)):
                candidate = dropout(cell(value, states[layer]))
                states[layer] = torch.where(present, candidate, states[layer])
                value = states[layer]
        return states[-1]

    def score_all(self, histories, user_ids=None):
        return F.linear(self.encode(histories), self.item_embedding.weight[1:], self.output_bias)

    @torch.no_grad()
    def enforce_padding_zero_(self):
        self.item_embedding.weight[0].zero_()
