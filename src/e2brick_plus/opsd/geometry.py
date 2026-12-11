"""Re-seated build geometry realization (Environment Fix 1 & Fix 2)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import bricknet
import numpy as np

from ..articulated_physics import check_articulated_realization
from ..backend import check_collision, realize_graph, validate_graph
from ..forest_geometry import edge_keys
from ..physics_bricknet import collider_geometry
from .prompts import frame_rotation

DEFAULT_RESOURCES = Path("data/resources")


@dataclass(frozen=True)
class AssemblyState:
    """Immutable assembly prefix state in the OPSD controller."""

    text: str = ""
    graph: object = None
    rotation: np.ndarray | None = None
    frame: str | None = None
    depth: int = 0
    y_shift_ldu: float = 0.0


def reseat_transforms(part_ids: tuple[int, ...], mats: np.ndarray, resources: Path = DEFAULT_RESOURCES) -> tuple[np.ndarray, float]:
    """Translate the entire build along LDraw Y (-Y is up) so its lowest vertex rests at y=0."""
    cat = bricknet.load_catalog()
    highest_y = -float("inf")
    for pid, mat in zip(part_ids, mats):
        stem = cat.id_to_stem[pid]
        verts, _ = collider_geometry(str(Path(resources) / "cvx" / f"{stem}.cvx.obj"))
        part_max_y = float((verts @ mat[:3, :3].T + mat[:3, 3])[:, 1].max())
        if part_max_y > highest_y:
            highest_y = part_max_y
    seated = mats.copy()
    seated[:, 1, 3] -= highest_y
    return seated, float(-highest_y)


def realize_reseated(
    state: AssemblyState,
    action: str,
    frame: str,
    resources: Path = DEFAULT_RESOURCES,
) -> tuple[AssemblyState | None, str]:
    """Parse, realize, rotate to root frame, re-seat on floor, and check collision."""
    tree = bricknet.parse_sample(state.text + action)
    if tree.error or len(tree.tree.parts) != state.depth + 1:
        return None, "native_parse_or_step_count"
    path = bricknet.tree_to_graph(tree.tree)
    pose, mats = realize_graph(path)
    if mats is None:
        return None, pose.reason
    rot = frame_rotation(frame)
    mats = mats.copy()
    mats[:, :3, :] = rot @ mats[:, :3, :]
    try:
        mats, y_shift = reseat_transforms(path.part_ids, mats, resources)
    except (OSError, ValueError):
        return None, "missing_geometry"

    if state.graph is not None:
        prev_mats = state.graph.transforms
        if not np.allclose(mats[:-1, :3, :3], prev_mats[:, :3, :3], atol=1e-8, rtol=0):
            return None, "installed_pose_changed"
        delta_t = mats[:-1, :3, 3] - prev_mats[:, :3, 3]
        if not np.allclose(delta_t[:, [0, 2]], 0.0, atol=1e-8, rtol=0) or not np.allclose(
            delta_t[:, 1], delta_t[0, 1], atol=1e-8, rtol=0
        ):
            return None, "installed_pose_changed"

    try:
        inferred = bricknet.parse_ldr(bricknet.graph_to_ldr(replace(path, transforms=mats)))
    except (KeyError, ValueError):
        return None, "connector_reconstruction"
    if (
        inferred.part_ids != path.part_ids
        or not np.allclose(inferred.transforms, mats, atol=1e-6, rtol=0)
        or not edge_keys(path) <= edge_keys(inferred)
        or (state.graph is not None and not edge_keys(state.graph) <= edge_keys(inferred))
    ):
        return None, "connector_reconstruction"

    g = replace(inferred, transforms=mats)
    for gate in (validate_graph(g), check_articulated_realization(g, mats)):
        if gate.status != "PASS":
            return None, gate.reason

    collision = check_collision(g.part_ids, mats, Path(resources))
    if collision.status != "PASS":
        return None, collision.reason

    return AssemblyState(state.text + action, g, rot, frame, state.depth + 1, y_shift), "PASS"
