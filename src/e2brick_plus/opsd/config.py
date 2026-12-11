"""Configuration dataclasses for PhysBrick-OPSD."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FRAMES: tuple[str, ...] = ("identity", "x90", "x180", "x270")
FRAME_ANGLES: dict[str, int] = {"identity": 0, "x90": 90, "x180": 180, "x270": 270}


@dataclass(frozen=True)
class RewardConfig:
    """Checker reward table (Page 4) and gating flags."""

    fail: float = -10.0  # finite numerical floor for -inf in reverse KL; closed-form KL also supports exact 0
    dead_end: float = -2.0
    unverifiable: float = -1.0
    uncertain: float = 0.0
    safe: float = 1.0
    untried: float = 0.0
    beta: float = 1.0
    min_eos_parts: int = 3
    active_labels: tuple[str, ...] = ("fail", "dead_end", "unverifiable", "uncertain", "safe")
    eos_satisfies_lookahead: bool = True
    ablate_dead_end_as_safe: bool = False

    def reward_for(self, label: str) -> float:
        if label == "dead_end" and self.ablate_dead_end_as_safe:
            label = "safe"
        if label != "untried" and label not in self.active_labels:
            return 0.0
        return float(getattr(self, label))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardConfig":
        payload = dict(data)
        if "active_labels" in payload:
            payload["active_labels"] = tuple(payload["active_labels"])
        return cls(**payload)


@dataclass(frozen=True)
class InferenceConfig:
    """OPSD inference and rollout collection settings (Pages 5, 8-9)."""

    root_width: int = 4
    step_width: int = 2
    lookahead_drafts: int = 2
    use_dead_end_veto: bool = True
    use_catalogue_rescue: bool = True
    max_backtracks: int = 2
    min_eos_parts: int = 3
    depth_limit: int = 12
    placement_limit: int = 48
    check_limit: int = 48
    draw_limit: int = 48
    geometry_limit: int = 512
    seconds: float = 120.0
    mechanics: bool = True
    eos_satisfies_lookahead: bool = True
    rescue_screen_cap: int = 12
    collect_data: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceConfig":
        return cls(**data)


@dataclass(frozen=True)
class TrainConfig:
    """OPSD LoRA distillation and baseline training settings (Pages 6-7)."""

    model_size: str = "0.6b"
    load_in_4bit: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    lr: float = 1.5e-5
    min_lr: float = 1.5e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    beta: float = 1.0
    lambda_gt: float = 0.1
    lambda_r1_kl: float = 0.0
    captions_per_round: int = 5000
    max_rounds: int = 3
    updates_per_round: int = 150
    warmup_updates: int = 15
    batch_states: int = 4
    gt_batch_size: int = 4
    val_interval: int = 25
    seed: int = 20261209
    arm: str = "opsd"  # opsd | winner_sft | opsd_no_dead_end | opsd_in_context

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        payload = dict(data)
        if "target_modules" in payload:
            payload["target_modules"] = tuple(payload["target_modules"])
        return cls(**payload)
