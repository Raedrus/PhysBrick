"""Multi-joint outcome learning and pre-check semantic configuration scoring."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .program_learning import (ProgramNetwork, ProgramFeatureEncoder, FrozenPartBank,
                               program_predictions, augment_context)


def behavior_context(arm):
    if arm == 'collect_first':
        return 'program_first'
    if arm in ('source_visual', 'articulated_visual', 'config_visual', 'collect_visual'):
        return 'program_visual'
    return 'program_transformer'


def precheck_context(context):
    """Hide observed check/visual channels in both training and inference."""
    result = context.clone()
    result[..., :8] = 0
    result[..., 12:18] = 0
    return result


class MultiJointNetwork(ProgramNetwork):
    def __init__(self, **args):
        super().__init__(**args)
        if self.architecture == 'program_transformer':
            self.head[-1] = nn.Linear(self.head[-1].in_features, 5)
        else:
            self.network[-1] = nn.Linear(self.network[-1].in_features, 5)

    def forward(self, *inputs, configuration=False):
        if configuration:
            inputs = (*inputs[:-1], precheck_context(inputs[-1]))
        return super().forward(*inputs)


class MultiJointEnsemble:
    def __init__(self, run, architecture, root, device='cpu'):
        from .semantic import color_table
        self.root, self.device = Path(root), device
        run = Path(run)
        self.captions = json.loads((run/'caption_vectors.json').read_text())
        palette = color_table(str(self.root/'data/resources'))
        self.members = []
        for seed in range(3):
            saved = torch.load(run/'checkpoints'/f'{architecture}_seed_{seed}.pt', map_location=device, weights_only=True)
            model = MultiJointNetwork(**saved['model_args']).to(device)
            model.load_state_dict(saved['state_dict'])
            bank = FrozenPartBank(saved['encoder_checkpoint'], device)
            encoder = ProgramFeatureEncoder(bank, palette, self.captions, cap=saved['model_args']['cap'])
            self.members.append((model.eval(), encoder, saved['normalization']))

    def add_captions(self, captions, vectors):
        self.captions.update({c: v.tolist() for c, v in zip(captions, vectors)})

    def predict(self, features, configuration=False):
        from .goal_evaluator import joint_selection_score
        all_values = []
        for model, encoder, norm in self.members:
            values = []
            for start in range(0, len(features), 32):
                rows = [encoder.encode(f) for f in features[start:start+32]]
                inputs = [torch.as_tensor(np.stack([r[i] for r in rows]), device=self.device) for i in range(8)]
                with torch.inference_mode():
                    output = model(*inputs, configuration=configuration)
                    if configuration:
                        value = output[:, 4].float().cpu().numpy()*norm['immediate_std']+norm['immediate_mean']
                    else:
                        value = program_predictions(output, norm)
                values.append(value)
            all_values.append(np.concatenate(values))
        prediction = np.mean(all_values, axis=0)
        return prediction if configuration else (prediction, joint_selection_score(prediction))
