"""PhysBrick-OPSD (on-policy self-distillation) environment, teacher, controller, and training."""

from .config import FRAMES, FRAME_ANGLES, InferenceConfig, RewardConfig, TrainConfig

__all__ = [
    "FRAMES",
    "FRAME_ANGLES",
    "InferenceConfig",
    "RewardConfig",
    "TrainConfig",
]
