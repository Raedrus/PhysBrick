"""Prompt formatting, frame tags, and token boundary checks for PhysBrick-OPSD."""
from __future__ import annotations

from math import cos, radians, sin
from typing import Sequence

import numpy as np

from .config import FRAMES, FRAME_ANGLES


def frame_rotation(frame: str) -> np.ndarray:
    """Return the exact 3x3 proper X-rotation matrix for a named root frame."""
    if frame not in FRAME_ANGLES:
        raise ValueError(f"Unknown frame {frame!r}; expected one of {FRAMES}")
    angle = FRAME_ANGLES[frame]
    if angle == 0:
        return np.eye(3, dtype=float)
    c, s = cos(radians(angle)), sin(radians(angle))
    # Exact integers for 90/180/270 so round-trip serialization stays crisp.
    if angle == 90:
        c, s = 0.0, 1.0
    elif angle == 180:
        c, s = -1.0, 0.0
    elif angle == 270:
        c, s = 0.0, -1.0
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def format_caption(caption: str, frame: str | None) -> str:
    """Attach the root frame tag when a frame has been selected."""
    if frame is None:
        return caption
    if frame not in FRAME_ANGLES:
        raise ValueError(f"Unknown frame {frame!r}; expected one of {FRAMES}")
    return f"{caption} [frame: {frame}]"


def format_hint_caption(caption: str, frame: str | None, safe_actions: Sequence[str]) -> str:
    """Attach compact verified safe-move hints for Audit A5 and the in-context extension."""
    base = format_caption(caption, frame)
    if not safe_actions:
        return base
    formatted = " ; ".join(action.strip().replace("\n", " / ") for action in safe_actions)
    return f"{base} [safe: {formatted}]"


def build_prompt_ids(tokenizer, caption: str, frame: str | None, prefix: str, *, safe_actions: Sequence[str] | None = None) -> list[int]:
    """Encode caption (+ frame tag + optional hints), newline, and build-so-far prefix."""
    text = format_hint_caption(caption, frame, safe_actions) if safe_actions is not None else format_caption(caption, frame)
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    return tokenizer.encode(text, add_special_tokens=False) + [nl_id] + tokenizer.encode(prefix, add_special_tokens=False)


def encode_action_ids(tokenizer, action: str, *, is_eos: bool = False) -> list[int]:
    """Encode a candidate move or EOS token."""
    if is_eos:
        return [int(tokenizer.eos_token_id)]
    return tokenizer.encode(action, add_special_tokens=False)


def stable_boundary(tokenizer, prefix: str, action: str) -> bool:
    """True when tokenizing prefix+action preserves prefix tokens as an exact prefix."""
    if not action:
        return False
    frozen = tokenizer.encode(prefix, add_special_tokens=False)
    combined = tokenizer.encode(prefix + action, add_special_tokens=False)
    return combined[: len(frozen)] == frozen
