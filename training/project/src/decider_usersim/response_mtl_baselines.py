"""MMoE/PLE categorical-response adaptations with train-only source features.

Routing follows the Apache-2.0 DeepCTR-Torch reference (not paper-author code),
commit 9eccef78e5810c61d6a04ddc7d96279e3db9c970. Its LICENSE and pinned source
are retained in the data3 third_party reference snapshot. The shared experts,
task-specific softmax gates and progressive task/shared streams are retained.
Input history pooling and categorical task towers are explicit adaptations.
"""
from __future__ import annotations
import torch
from torch import nn
from decider_usersim.response_baselines import FEEDBACK_KEYS

ARCHITECTURES = ('mmoe', 'ple')


def expert(input_dim, output_dim, dropout):
    return nn.Sequential(nn.Linear(input_dim, 2 * output_dim), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(2 * output_dim, output_dim), nn.ReLU(), nn.Dropout(dropout))


class MMoECore(nn.Module):
    """Shared expert bank with a separate input-dependent gate for every task."""
    def __init__(self, input_dim, output_dim, n_tasks, n_experts=8, dropout=.1):
        super().__init__()
        self.n_tasks = n_tasks
        self.experts = nn.ModuleList(expert(input_dim, output_dim, dropout) for _ in range(n_experts))
        self.gates = nn.ModuleList(nn.Linear(input_dim, n_experts, bias=False) for _ in range(n_tasks))

    def forward(self, inputs):
        values = torch.stack([network(inputs) for network in self.experts], 1)
        return [torch.bmm(gate(inputs).softmax(-1).unsqueeze(1), values).squeeze(1)
                for gate in self.gates]


class PLECore(nn.Module):
    """Two CGC extraction levels; shared gates see every task's expert bank."""
    def __init__(self, input_dim, output_dim, n_tasks, n_levels=2,
                 specific_experts=2, shared_experts=2, dropout=.1):
        super().__init__()
        self.num_tasks, self.num_levels = n_tasks, n_levels
        self.specific_expert_num, self.shared_expert_num = specific_experts, shared_experts
        self.specific_experts = nn.ModuleList()
        self.shared_experts = nn.ModuleList()
        self.specific_gate_dnn_final_layer = nn.ModuleList()
        self.shared_gate_dnn_final_layer = nn.ModuleList()
        # Empty gate hidden units matches the pinned library's direct linear
        # softmax gates. The terminal shared stream is retained but not scored.
        self.gate_dnn_hidden_units = ()
        for level in range(n_levels):
            width = input_dim if level == 0 else output_dim
            self.specific_experts.append(nn.ModuleList(nn.ModuleList(
                expert(width, output_dim, dropout) for _ in range(specific_experts)) for _ in range(n_tasks)))
            self.shared_experts.append(nn.ModuleList([nn.ModuleList(
                expert(width, output_dim, dropout) for _ in range(shared_experts))]))
            self.specific_gate_dnn_final_layer.append(nn.ModuleList(
                nn.Linear(width, specific_experts + shared_experts, bias=False) for _ in range(n_tasks)))
            self.shared_gate_dnn_final_layer.append(nn.Linear(width,
                n_tasks * specific_experts + shared_experts, bias=False))

    def cgc_net(self, inputs, level_num):
        specific = [network(inputs[task]) for task, bank in enumerate(self.specific_experts[level_num])
                    for network in bank]
        shared = [network(inputs[-1]) for network in self.shared_experts[level_num][0]]
        outputs = []
        for task, gate in enumerate(self.specific_gate_dnn_final_layer[level_num]):
            values = torch.stack(specific[task * self.specific_expert_num:
                (task + 1) * self.specific_expert_num] + shared, 1)
            outputs.append(torch.bmm(gate(inputs[task]).softmax(-1).unsqueeze(1), values).squeeze(1))
        values = torch.stack(specific + shared, 1)
        gate = self.shared_gate_dnn_final_layer[level_num](inputs[-1]).softmax(-1)
        outputs.append(torch.bmm(gate.unsqueeze(1), values).squeeze(1))
        return outputs

    def forward(self, inputs):
        streams = [inputs] * (self.num_tasks + 1)
        for level in range(self.num_levels):
            streams = self.cgc_net(streams, level)
        return streams[:-1]


class SourceMTLResponseModel(nn.Module):
    """Same feature schema/budget as DIN/KuaiSim; observed-task categorical CE.

History item, static metadata and past-feedback vectors are mask-mean pooled.
No current target response, answer, review or task-label feature is encoded.
KuaiSAR uses ten distinct gates/towers; MovieLens has one task and therefore
is explicitly the single-task gated-expert limit rather than MTL evidence.
"""
    def __init__(self, prep, architecture='mmoe', dim=32, dropout=.1):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError('Unknown MTL response architecture')
        self.architecture, self.prep, self.dim = architecture, prep, dim
        self.item_embedding = nn.Embedding(len(prep['items']) + 1, dim, padding_idx=0)
        self.user_embedding = nn.Embedding(len(prep['users']) + 1, dim, padding_idx=0)
        self.metadata_embedding = nn.Embedding(prep['feature_buckets'] + 1, dim, padding_idx=0)
        self.feedback_encoder = nn.Linear(len(FEEDBACK_KEYS), dim)
        self.item_norm = nn.LayerNorm(dim)
        self.input_norm = nn.LayerNorm(4 * dim)
        self.specs = list(prep['specs'].values())
        self.max_options = max(s['n_options'] for s in self.specs)
        self.core = MMoECore(4 * dim, dim, len(self.specs), dropout=dropout) if architecture == 'mmoe' else (
            PLECore(4 * dim, dim, len(self.specs), dropout=dropout))
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim, spec['n_options'], bias=False)) for spec in self.specs)
        self.enforce_padding_zero_()

    def enforce_padding_zero_(self):
        with torch.no_grad():
            for emb in (self.item_embedding, self.user_embedding, self.metadata_embedding):
                emb.weight[0].zero_()

    def item_encoding(self, ids, metadata):
        mask = metadata.ne(0).unsqueeze(-1)
        pooled = (self.metadata_embedding(metadata) * mask).sum(-2) / mask.sum(-2).clamp_min(1)
        return self.item_norm(self.item_embedding(ids) + pooled)

    def encode(self, batch):
        target = self.item_encoding(batch['target_ids'], batch['target_features'])
        history = self.item_encoding(batch['history_ids'], batch['history_features'])
        mask = batch['history_mask'].unsqueeze(-1)
        history = history + self.feedback_encoder(batch['history_feedback'])
        interest = (history * mask).sum(1) / mask.sum(1).clamp_min(1)
        user = self.user_embedding(batch['users'])
        return self.input_norm(torch.cat((interest, target, interest * target, user), -1))

    def forward(self, batch):
        hidden = self.core(self.encode(batch))
        result = torch.full((len(batch['users']), self.max_options), -torch.inf,
            device=hidden[0].device, dtype=hidden[0].dtype)
        for task, (tower, spec) in enumerate(zip(self.heads, self.specs)):
            selected = batch['task_ids'].eq(task)
            if selected.any():
                result[selected, :spec['n_options']] = tower(hidden[task][selected])
        if not bool(torch.isfinite(result).any(-1).all()):
            raise ValueError('Batch contains an unknown/unscored task')
        return result
