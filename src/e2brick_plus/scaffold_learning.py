"""Learned distribution over typed part/port/pose programs and scaffold context."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .goal_scaffold import SCAFFOLD_DIM
from .multijoint_learning import precheck_context
from .program_learning import ProgramNetwork, FrozenPartBank
from .shared_goal_learning import SharedFeatureEncoder, VISUAL_DIM


class ScaffoldFeatureEncoder(SharedFeatureEncoder):
    def encode(self, features):
        values = list(super().encode(features))
        goal = np.asarray(features['scaffold_descriptor'], np.float32)
        if goal.shape != (SCAFFOLD_DIM,) or not np.isfinite(goal).all():
            raise ValueError('invalid observed scaffold descriptor')
        values[6] = np.r_[values[6], goal]
        return tuple(values)


class ScaffoldProposalNetwork(ProgramNetwork):
    def __init__(self, **args):
        super().__init__(**args)
        if self.architecture != 'program_transformer':
            raise ValueError('Stage9 specifies the typed-program Transformer')
        self.caption = nn.Linear(2 * VISUAL_DIM + SCAFFOLD_DIM, args.get('width', 128))
        # Immediate visual gain, following-two-decision gain, log checker work,
        # and observed immediate checker-rejection probability.
        self.head[-1] = nn.Linear(self.head[-1].in_features, 4)

    def forward(self, *inputs):
        # Candidate check results, images and controller/budget channels cannot
        # enter either proposal fitting or proposal inference.
        return super().forward(*inputs[:-1], precheck_context(inputs[-1]))


def predictions(output, normalization):
    a = output.detach().float().cpu().numpy()
    return np.c_[a[:, 0] * normalization['immediate_std'] + normalization['immediate_mean'],
                 a[:, 1] * normalization['future_std'] + normalization['future_mean'],
                 np.maximum(0., np.expm1(np.clip(a[:, 2], 0, 8))),
                 1 / (1 + np.exp(-np.clip(a[:, 3], -40, 40)))]


class ScaffoldProposalEnsemble:
    def __init__(self, run, root, device='cpu'):
        from .semantic import color_table
        run = Path(run); self.device = device; self.members = []
        self.captions = json.loads((run / 'caption_vectors.json').read_text())
        palette = color_table(str(Path(root) / 'data/resources'))
        summary = json.loads((run / 'summary.json').read_text())
        for seed in summary['seeds']:
            p = run / 'checkpoints' / f'scaffold_proposer_seed_{seed}.pt'
            saved = torch.load(p, map_location=device, weights_only=True)
            model = ScaffoldProposalNetwork(**saved['model_args']).to(device)
            model.load_state_dict(saved['state_dict'])
            bank = FrozenPartBank(saved['encoder_checkpoint'], device)
            encoder = ScaffoldFeatureEncoder(bank, palette, self.captions)
            self.members.append((model.eval(), encoder, saved['normalization']))

    def add_captions(self, captions, vectors):
        self.captions.update({c: np.asarray(v).tolist() for c, v in zip(captions, vectors)})

    def predict(self, features):
        if not features:
            return np.empty((0, 4))
        members = []
        for model, encoder, norm in self.members:
            result = []
            for start in range(0, len(features), 32):
                rows = [encoder.encode(f) for f in features[start:start+32]]
                inputs = [torch.as_tensor(np.stack([r[i] for r in rows]), device=self.device) for i in range(8)]
                with torch.inference_mode():
                    result.append(predictions(model(*inputs), norm))
            members.append(np.concatenate(result))
        return np.mean(members, axis=0)

    def distribution(self, features, geometric_scores, temperature=.4):
        values = self.predict(features)
        scores = values[:, 0] + .5 * values[:, 1] - .1 * np.log1p(values[:, 2]) + geometric_scores
        logits = (scores - scores.max()) / temperature
        probabilities = np.exp(np.clip(logits, -80, 0))
        return scores, probabilities / probabilities.sum(), values
