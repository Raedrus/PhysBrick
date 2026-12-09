"""Joint outcome model with a reference-free visual-progress proxy head."""
import numpy as np
import torch
from torch import nn

from .evaluator import RelationalEvaluator, FlatEvaluator, masked_loss, predictions


def make_joint_model(architecture, shapes):
    if architecture == 'relational':
        model = RelationalEvaluator(shapes[0][-1], shapes[1][-1], shapes[3][-1])
        model.head[-1] = nn.Linear(64, 4)
    elif architecture == 'flat_mlp':
        model = FlatEvaluator(shapes)
        model.network[-1] = nn.Linear(64, 4)
    else:
        raise ValueError(architecture)
    return model


def append_observed_visual(inputs, observed_logits, normalization):
    observed = torch.as_tensor(observed_logits, dtype=inputs[0].dtype, device=inputs[0].device)
    mean = torch.as_tensor(normalization['observed_mean'], device=observed.device)
    std = torch.as_tensor(normalization['observed_std'], device=observed.device)
    return (*inputs[:3], torch.cat([inputs[3], (observed-mean)/std], -1))


def joint_loss(output, y, mask, weights, goal_target, goal_mask):
    base = masked_loss(output[:, :3], y, mask, weights)
    w = weights * goal_mask
    goal = torch.nn.functional.smooth_l1_loss(output[:, 3], goal_target, reduction='none')
    return base + .5*(goal*w).sum()/w.sum().clamp(min=1)


def joint_predictions(output, normalization):
    core = predictions(output[:, :3])
    goal = output[:, 3].detach().cpu().numpy()*normalization['goal_std']+normalization['goal_mean']
    return np.c_[core, goal]


def joint_selection_score(prediction):
    return prediction[:, 3]-2*prediction[:, 0]-.15*np.log1p(prediction[:, 1])


class JointDecisionEvaluator:
    """Load a frozen ensemble and rank observed candidates without future labels."""
    def __init__(self, bundle_path, device='cpu'):
        import json
        from pathlib import Path
        from .evaluator import DecisionEncoder
        self.device = device
        self.bundle = json.loads(Path(bundle_path).read_text())
        self.models = []
        for path in self.bundle['checkpoints']:
            saved = torch.load(path, map_location=device, weights_only=True)
            spec = saved['encoder']
            encoder = DecisionEncoder(spec['part_ids'], spec['colors'], spec['maximum_graph_nodes'])
            model = make_joint_model(saved['architecture'], saved['tensor_shapes']).to(device)
            model.load_state_dict(saved['state_dict'])
            self.models.append(model.eval())
            self.encoder = encoder
            self.normalization = saved['normalization']

    def predict(self, features):
        from .evaluator import stack_features
        rows = [{'features': f} for f in features]
        inputs = append_observed_visual(stack_features(self.encoder, rows, self.device),
            [f['observed_visual_logits'] for f in features], self.normalization)
        with torch.inference_mode():
            result = np.mean([joint_predictions(m(*inputs), self.normalization) for m in self.models], axis=0)
        return result, joint_selection_score(result)
