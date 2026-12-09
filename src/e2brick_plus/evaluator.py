"""Observed-only decision encoding and information-matched learned evaluators.

The encoder accepts a feature dictionary, never an outcome/provenance record.
Both architectures receive exactly the same node, edge and global tensors.
"""
from collections import Counter
import hashlib
import json
import math
import re

import numpy as np
import torch
from torch import nn

FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed', 'retained_identity')
MODES = ('continue', 'rebuild_last_1', 'rebuild_last_2')
MECHANISMS = ('single_part', 'program_reuse', 'program_interface_transfer')


def caption_hash(text, size=64):
    result = np.zeros(size, dtype=np.float32)
    for token in re.findall(r'[a-z0-9]+', text.lower()):
        digest = hashlib.sha256(token.encode()).digest()
        result[int.from_bytes(digest[:4], 'little') % size] += 1 if digest[4] % 2 else -1
    return result / max(float(np.linalg.norm(result)), 1)


class DecisionEncoder:
    """TRAIN-fit vocabularies; fixed padding is an encoding version, not a limit on research."""
    def __init__(self, part_ids, colors, maximum_graph_nodes=16):
        self.part_ids = list(part_ids)
        self.colors = list(colors)
        self.maximum_graph_nodes = maximum_graph_nodes
        self.pmap = {v: i + 1 for i, v in enumerate(self.part_ids)}
        self.cmap = {v: i + 1 for i, v in enumerate(self.colors)}

    @classmethod
    def fit(cls, train_features, maximum_graph_nodes=16):
        return cls(sorted({p for f in train_features for k in ('observed_parent', 'candidate_endpoint')
                           for p in f[k]['part_ids']}),
                   sorted({p for f in train_features for k in ('observed_parent', 'candidate_endpoint')
                           for p in f[k]['colors']}), maximum_graph_nodes)

    def specification(self):
        return {'part_ids': self.part_ids, 'colors': self.colors,
                'maximum_graph_nodes': self.maximum_graph_nodes,
                'caption': '64-dimensional signed SHA256 token hash; no fitted DEV vocabulary',
                'coordinates': 'fixed world frame; translations divided by 100 LDraw units',
                'unknown_part_color_index': 0, 'feature_version': 'observed_decision_v1'}

    def encode(self, f):
        cap = self.maximum_graph_nodes
        nodes = np.zeros((2 * cap, len(self.part_ids) + len(self.colors) + 19), np.float32)
        # family channels + endpoint connector indices + relative yaw + flip + rotation
        edges = np.zeros((2 * cap, 2 * cap, 13), np.float32)
        mask = np.zeros(2 * cap, np.float32)
        pdim, cdim = len(self.part_ids) + 1, len(self.colors) + 1
        for role, key in enumerate(('observed_parent', 'candidate_endpoint')):
            g = f[key]
            n = len(g['part_ids'])
            if n > cap:
                raise ValueError('Observed graph exceeds registered encoder padding; register a larger version')
            for i, (pid, color, mat) in enumerate(zip(g['part_ids'], g['colors'], g['transforms'])):
                at = role * cap + i
                nodes[at, self.pmap.get(pid, 0)] = 1
                nodes[at, pdim + self.cmap.get(color, 0)] = 1
                pose = np.asarray(mat, np.float32)[:3].copy()
                pose[:, 3] /= 100
                # Preserve full observed orientation/position, role and retention status.
                extra = [*pose.flatten(), float(role == 0), float(role == 1),
                         float(i < f['retained_part_count']), pid / 14583, color / 10000]
                nodes[at, pdim + cdim:] = extra
                mask[at] = 1
            for e in g['edges']:
                a, b = role * cap + e['a'], role * cap + e['b']
                base = np.zeros(13, np.float32)
                base[FAMILIES.index(e['family'])] = 1
                base[6:] = [e['a_conn'] / 100, e['b_conn'] / 100, e['yaw'] / math.pi,
                            float(e['flip']), *np.asarray(e['rot']) / math.pi]
                edges[a, b] = base
                reverse = base.copy()
                reverse[6:8] = base[7:5:-1]
                reverse[8] *= -1
                reverse[10:] *= -1
                edges[b, a] = reverse
        for i in range(f['retained_part_count']):
            edges[i, cap + i, 5] = edges[cap + i, i, 5] = 1
        checks = f['observed_candidate_checks']
        utilization = [c['capacity_multiplier'] for c in checks if c['capacity_multiplier'] is not None]
        last = checks[-1] if checks else {}
        global_features = np.r_[caption_hash(f['caption']),
            [f['retained_part_count'] / cap, f['added_part_count'] / cap,
             f['caption_retrieval_score'], f['remaining_program_steps'] / 10,
             len(checks) / cap, max(utilization, default=0),
             float(last.get('ground_contacts') or 0) / 100,
             float(last.get('body_contacts') or 0) / 100],
            [float(f['mode'] == m) for m in MODES],
            [float(f['mechanism'] == m) for m in MECHANISMS]].astype(np.float32)
        return nodes, edges, mask, global_features


def stack_features(encoder, rows, device='cpu'):
    encoded = [encoder.encode(r['features']) for r in rows]
    return tuple(torch.as_tensor(np.stack([r[i] for r in encoded]), device=device)
                 for i in range(4))


def target_tensors(rows, device='cpu'):
    keys = ('future_equilibrium_or_load_rejection', 'future_checker_requests', 'future_solver_calls')
    y = np.zeros((len(rows), 3), np.float32)
    mask = np.zeros_like(y)
    for i, row in enumerate(rows):
        for j, key in enumerate(keys):
            target = row['targets'][key]
            if target['mask']:
                y[i, j] = target['value'] if j == 0 else np.log1p(target['value'])
                mask[i, j] = 1
    counts = Counter(r['provenance']['group_id'] for r in rows)
    weights = np.asarray([1 / counts[r['provenance']['group_id']] for r in rows], np.float32)
    weights /= weights.mean()
    return (torch.as_tensor(y, device=device), torch.as_tensor(mask, device=device),
            torch.as_tensor(weights, device=device))


class RelationalEvaluator(nn.Module):
    def __init__(self, node_dim, edge_dim, global_dim, hidden=64):
        super().__init__()
        self.node = nn.Linear(node_dim, hidden)
        self.edge = nn.Sequential(nn.Linear(edge_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.messages = nn.ModuleList([nn.Linear(hidden * 2, hidden) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.head = nn.Sequential(nn.Linear(hidden * 4 + global_dim, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, nodes, edges, mask, global_features):
        h = torch.nn.functional.silu(self.node(nodes)) * mask[..., None]
        adjacency = edges[..., :6].sum(-1).clamp(max=1)
        degree = adjacency.sum(-1, keepdim=True).clamp(min=1)
        edge_h = (self.edge(edges) * adjacency[..., None]).sum(2) / degree
        for layer, norm in zip(self.messages, self.norms):
            message = adjacency @ h / degree + edge_h
            h = norm(h + torch.nn.functional.silu(layer(torch.cat([h, message], -1)))) * mask[..., None]
        pooled = []
        cap = h.shape[1] // 2
        for start in (0, cap):
            part, present = h[:, start:start + cap], mask[:, start:start + cap, None]
            pooled += [(part * present).sum(1) / present.sum(1).clamp(min=1),
                       part.masked_fill(present == 0, -1e6).max(1).values]
        return self.head(torch.cat([*pooled, global_features], -1))


class FlatEvaluator(nn.Module):
    def __init__(self, shapes, hidden=16):
        super().__init__()
        size = sum(int(np.prod(s)) for s in shapes)
        self.network = nn.Sequential(nn.Linear(size, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, *inputs):
        return self.network(torch.cat([t.flatten(1) for t in inputs], -1))


def masked_loss(prediction, targets, mask, weights):
    loss = torch.cat([torch.nn.functional.binary_cross_entropy_with_logits(
        prediction[:, :1], targets[:, :1], reduction='none'),
        torch.nn.functional.smooth_l1_loss(prediction[:, 1:], targets[:, 1:], reduction='none')], 1)
    w = mask * weights[:, None]
    return ((loss * w).sum(0) / w.sum(0).clamp(min=1)).sum()


def predictions(output):
    array = output.detach().cpu().numpy()
    return np.c_[1 / (1 + np.exp(-np.clip(array[:, 0], -40, 40))),
                 np.maximum(0, np.expm1(np.clip(array[:, 1:], 0, 8)))]


def predictive_metrics(rows, prediction):
    labels = ('future_equilibrium_or_load_rejection', 'future_checker_requests', 'future_solver_calls')
    result = {}
    for j, key in enumerate(labels):
        indices = [i for i, r in enumerate(rows) if r['targets'][key]['mask']]
        y = np.asarray([rows[i]['targets'][key]['value'] for i in indices], float)
        p = prediction[indices, j]
        if j == 0:
            positive, negative = p[y == 1], p[y == 0]
            auc = float(((positive[:, None] > negative).mean() +
                         .5 * (positive[:, None] == negative).mean())) if len(positive) and len(negative) else None
            clipped = np.clip(p, 1e-6, 1 - 1e-6)
            bins = [np.where((p >= lo) & (p < lo + .2 + (1e-9 if lo > .7 else 0)))[0]
                    for lo in np.arange(0, 1, .2)]
            result[key] = {'n': len(y), 'positive': int(y.sum()), 'AUROC': auc,
                          'Brier': float(np.mean((p - y) ** 2)),
                          'NLL': float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
                          'ECE_5_bins': float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)) / len(y))}
        else:
            result[key] = {'n': len(y), 'MAE': float(np.mean(np.abs(p - y))),
                          'RMSE': float(np.sqrt(np.mean((p - y) ** 2)))}
    return result


def selected_outcomes(rows, prediction, selector='learned'):
    """Identical complete-label pools; label filtering is evaluation-only."""
    parents = {}
    for i, r in enumerate(rows):
        parent = r['sample_id'].rsplit('_candidate_', 1)[0]
        parents.setdefault(parent, []).append(i)
    details = []
    for parent, all_indices in parents.items():
        indices = [i for i in all_indices if rows[i]['targets']['future_equilibrium_or_load_rejection']['mask']
                   and rows[i]['targets']['future_checker_requests']['mask']]
        if len(indices) < 2:
            continue
        truth = {i: rows[i]['targets']['future_equilibrium_or_load_rejection']['value'] +
                 .025 * rows[i]['targets']['future_checker_requests']['value'] for i in indices}
        if selector == 'first':
            chosen = min(indices, key=lambda i: int(rows[i]['sample_id'].rsplit('_', 1)[1]))
        elif selector == 'immediate_load':
            chosen = min(indices, key=lambda i: max((c['capacity_multiplier'] or 0
                for c in rows[i]['features']['observed_candidate_checks']), default=0))
        elif selector == 'oracle':
            chosen = min(indices, key=lambda i: truth[i])
        else:
            chosen = min(indices, key=lambda i: prediction[i, 0] + .025 * prediction[i, 1])
        details.append({'parent': parent, 'group': rows[chosen]['provenance']['group_id'],
                        'candidate': rows[chosen]['sample_id'], 'pool_size': len(indices),
                        'risk': rows[chosen]['targets']['future_equilibrium_or_load_rejection']['value'],
                        'checker_requests': rows[chosen]['targets']['future_checker_requests']['value'],
                        'regret': truth[chosen] - min(truth.values())})
    if not details:
        return {'parents': 0, 'details': []}
    return {'parents': len(details), 'groups': len({d['group'] for d in details}),
            'mean_selected_risk': float(np.mean([d['risk'] for d in details])),
            'mean_checker_requests': float(np.mean([d['checker_requests'] for d in details])),
            'mean_regret': float(np.mean([d['regret'] for d in details])), 'details': details}
