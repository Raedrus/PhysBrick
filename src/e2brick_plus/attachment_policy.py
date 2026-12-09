"""Signed candidate grounding and execution-weighted later-attachment values."""

import re

import numpy as np
import torch
from torch import nn

from .operation_value import operation_menu

ACTIONS = ('continue', 'alternative', 'restore', 'no_edit')


def direction_value(caption):
    sides = set(re.findall(r'\b(?:left|right)(?=-hand\b|\b)', caption.lower()))
    return -1 if sides == {'left'} else 1 if sides == {'right'} else 0


def signed_spatial_match(graph, candidate, caption):
    """Project the proposed part centroid onto the registered world X axis."""
    if candidate is None:
        return 0.
    observed = graph.transforms[:, 0, 3]
    added = candidate.endpoint.transforms[len(candidate.base.part_ids):, 0, 3]
    mid = (observed.min() + observed.max()) / 2
    span = max(float(np.ptp(observed)) / 2, 20.)
    return float(np.clip((added.mean() - mid)/span, -2, 2)) * direction_value(caption)


class AttachmentValue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width+5), nn.Linear(width+5, 32),
                                    nn.SiLU(), nn.Linear(32, 7))

    def forward(self, state, available, history, early):
        flags = torch.cat((available[..., :3].to(state), history.to(state)[..., None],
                           early.to(state)[..., None]), dim=-1)
        v = self.layers(torch.cat((state, flags), dim=-1))
        execution = v[..., :4].masked_fill(~available, -torch.inf)
        success = v[..., 4:]
        return execution, success


def marginal_success(execution_logits, success_logits):
    """No edit occupies probability mass with a fixed zero success probability."""
    probability = torch.softmax(execution_logits, dim=-1)
    return (probability[..., :3] * torch.sigmoid(success_logits)).sum(-1)


def available_actions(graph, protected, checks):
    menu = operation_menu(graph, protected, checks)
    return [menu[op] == 'POSSIBLE' for op in ACTIONS[:3]] + [True]


class AttachmentSelector:
    def __init__(self, frozen, head, inputs, margin, early):
        self.frozen, self.head, self.inputs = frozen, head, inputs
        self.margin, self.early = margin, early

    def __call__(self, graph, protected, row, mechanics, remaining, episodes, cache):
        predictions, chosen = [], None
        possible = available_actions(graph, protected, remaining)
        best = self.margin
        baseline = None
        for ep in (None, *episodes):
            features = self.inputs.prepare(graph, row['caption'], ep, mechanics=mechanics)
            state = self.frozen.representation(features, utility=True, cache=cache)
            mask = torch.tensor(possible, device=state.device)
            logits, outcome = self.head(state, mask, torch.tensor(ep is not None, device=state.device),
                                        torch.tensor(self.early, device=state.device))
            value = float(marginal_success(logits, outcome))
            baseline = value if baseline is None else baseline
            difference = value-baseline
            predictions.append(dict(episode=None if ep is None else ep['id'], value=value,
                gain=difference, operation_probability=dict(zip(ACTIONS, torch.softmax(logits, -1).tolist())),
                conditional_success=dict(zip(ACTIONS, [*torch.sigmoid(outcome).tolist(), 0.]))))
            if ep is not None and difference > best:
                best, chosen = difference, ep
        return chosen, dict(predictions=predictions, structural_mask=dict(zip(ACTIONS,possible)),
                            abstention_margin=self.margin, no_episode_value=baseline)


def installed_operation(cut, site, ordinary, *, installed):
    if not installed:
        return 'no_edit'
    if cut:
        return 'restore'
    if ordinary is None:
        raise ValueError('an installed uncut move requires a native ordinary reference')
    def pack(point):
        return None if point is None else tuple(point)
    return 'continue' if pack(site)==pack(ordinary['site']) else 'alternative'
