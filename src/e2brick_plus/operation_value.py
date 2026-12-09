"""Predict incremental history value over a pre-action operation menu."""

import math

import torch
from torch import nn

from .interface_generation import exposed_ports

OPERATIONS = ('continue', 'alternative', 'restore')


def operation_menu(graph, protected, remaining):
    """Structural possibilities only. A sampled or admissible edit is still unknown."""
    ports = exposed_ports(graph)
    suffix = len(graph.part_ids) - len(protected.part_ids)
    return {
        'continue': 'POSSIBLE' if remaining >= 1 else 'UNAVAILABLE',
        'alternative': ('POSSIBLE' if remaining >= 1 and ports else 'UNAVAILABLE'),
        'restore': 'POSSIBLE' if remaining >= 2 and suffix >= 1 else 'UNAVAILABLE',
    }


class OperationValue(nn.Module):
    def __init__(self, width=128, *, continuation_only=False):
        super().__init__()
        self.continuation_only = continuation_only
        self.readout = nn.Sequential(nn.Linear(width+6, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, states, operations, menus):
        codes = torch.nn.functional.one_hot(operations, num_classes=len(OPERATIONS))
        return self.readout(torch.cat((states, codes.to(states), menus.to(states)), dim=-1)).squeeze(-1)


class EpisodePolicy:
    def __init__(self, frozen, head, inputs, margin):
        self.frozen, self.head = frozen, head
        self.inputs, self.margin = inputs, margin

    def __call__(self, graph, protected, row, mechanics, remaining, candidates, cache):
        menu = operation_menu(graph, protected, remaining)
        eligible = [op for op in OPERATIONS if menu[op] == 'POSSIBLE'
                    and (not self.head.continuation_only or op == 'continue')]
        predictions = {}
        best, chosen, best_operation = self.margin, None, None
        for episode in candidates:
            values = predictions[episode['id']] = dict.fromkeys(OPERATIONS)
            if not eligible:
                continue
            inputs = self.inputs.prepare(graph, row['caption'], episode, mechanics=mechanics)
            value = self.frozen.representation(inputs, utility=True, cache=cache)
            ops = torch.tensor([OPERATIONS.index(op) for op in eligible], device=value.device)
            mask = torch.tensor([menu[op] == 'POSSIBLE' for op in OPERATIONS], device=value.device)
            estimates = self.head(value.expand(len(eligible), -1), ops, mask.expand(len(eligible), -1))
            for op, estimate in zip(eligible, estimates.tolist()):
                if not math.isfinite(estimate):
                    raise ValueError('nonfinite operational utility')
                values[op] = estimate
                if estimate > best:
                    best, chosen, best_operation = estimate, episode, op
        return chosen, {
            'predictions': predictions,
            'pre_action_menu': menu,
            'no_episode_gain': 0.,
            'margin': self.margin,
            'planned_operation': best_operation,
            'policy_recommended_episode': None if chosen is None else chosen['id'],
        }
