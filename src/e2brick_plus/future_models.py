"""Small reproducible gain estimators and a linear control on identical inputs."""
import numpy as np
import torch
from torch import nn


class GainModel(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.head = (nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 1))
                     if hidden else nn.Linear(width, 1))

    def forward(self, features):
        return self.head((features-self.mean)/self.scale).squeeze(-1)

    def predict(self, features):
        with torch.inference_mode():
            return self(torch.as_tensor(np.asarray(features), dtype=torch.float32)).numpy()


def load_gain(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = GainModel(**state['model_args'])
    model.load_state_dict(state['weights'])
    return model.eval()
