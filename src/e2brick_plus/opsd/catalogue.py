"""Self-contained catalogue attachment menu for Step 5 rescue (no recipe bank)."""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from itertools import islice, zip_longest
from pathlib import Path
from typing import Iterator

import bricknet
import numpy as np
from bricknet.graph import _part_info
from bricknet.tree import i2id, id2i

from ..connector_learning import FAMILIES, mating_class
from ..physics_bricknet import collider_geometry
from .geometry import DEFAULT_RESOURCES

DEFAULT_TABLE_PATH = Path("outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_attachment_table.json")
DEFAULT_PROFILES_PATH = Path("outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_joint_profiles.json")


def _interleave(groups) -> Iterator[str]:
    for row in zip_longest(*groups):
        for item in row:
            if item is not None:
                yield item


def _native_edges(pc, cc) -> Iterator[str]:
    kind = mating_class(pc, cc)
    if kind == 5:
        return
    fam = FAMILIES[kind]
    pa = i2id(pc[3])
    ch = i2id(cc[3])
    if fam == "stud":
        for yaw in (0, 90, 180, 270):
            yield f"stud {pc[1]} {pa} {cc[1]} {ch} {yaw}"
    elif fam == "axle":
        for flip in ("regular", "flip"):
            for slide in (0, 10, -10):
                for yaw in (0, 90):
                    yield f"axle {pc[1]} {pa} {cc[1]} {ch} {flip} {yaw} {slide}"
    else:
        pre = f"{fam} {i2id(int(pc[1]))} {pc[2]} {pa} {ch}"
        if fam == "fixed":
            yield pre
        elif fam == "hinge":
            for flip in ("regular", "flip"):
                for yaw in (0, 90, 180, 270):
                    yield f"{pre} {flip} {yaw}"
        elif fam == "ball":
            for angles in ("0 0 0", "90 0 0", "0 0 90", "0 90 0"):
                yield f"{pre} {angles}"


def _receiving_port(command: str, host_id: int) -> int:
    fields = command.split()
    if fields[0] in {"stud", "axle"}:
        key = (fields[1], None, id2i(fields[2]))
    else:
        key = (str(id2i(fields[1])), fields[2], id2i(fields[3]))
    return _part_info(host_id).flat_of[key]


@lru_cache(maxsize=4096)
def _connector_directions(part_id: int, resources: Path = DEFAULT_RESOURCES) -> np.ndarray:
    frames = _part_info(part_id).frames
    stem = bricknet.load_catalog().id_to_stem[part_id]
    vertices, _ = collider_geometry(str(Path(resources) / "cvx" / f"{stem}.cvx.obj"))
    centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    axes = frames[:, :3, 1]
    projections = np.sum(axes * (frames[:, :3, 3] - centre), axis=1)
    return axes * np.sign(np.where(np.abs(projections) < 1e-6, 0.0, projections))[:, None]


def _profile_signature(tokens: list[str]) -> str:
    if tokens[0] in {"stud", "axle"}:
        return " ".join((tokens[0], tokens[1], tokens[3]))
    return " ".join(tokens[:3])


class CatalogueRescue:
    """Provides diversified catalogue attachments using expanded_attachment_table + joint_profiles."""

    def __init__(
        self,
        table_path: Path = DEFAULT_TABLE_PATH,
        profiles_path: Path = DEFAULT_PROFILES_PATH,
        resources: Path = DEFAULT_RESOURCES,
    ) -> None:
        self.resources = Path(resources)
        self.empirical: dict[str, list[str]] = json.loads(Path(table_path).read_text())
        raw_prof = json.loads(Path(profiles_path).read_text())
        self.legacy = "schema" not in raw_prof
        self.profiles = raw_prof if self.legacy else raw_prof["profiles"]

    def _templates(self, tokens: list[str]):
        group = _profile_signature(tokens)
        start = 5
        if self.legacy and tokens[0] in {"stud", "axle"}:
            group = " ".join((tokens[0], tokens[1], tokens[4]))
            start = 6
        return (" ".join(tokens[:start] + fields.split()) for fields in self.profiles.get(group, ()))

    @lru_cache(maxsize=4096)
    def pair_menu(self, parent_id: int, child_id: int) -> tuple[str, ...]:
        by_family: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        for port in _part_info(parent_id).conns:
            for other in _part_info(child_id).conns:
                lines = _native_edges(port, other)
                first = next(lines, None)
                if first is None:
                    continue
                tokens = first.split()
                family = tokens[0]
                by_family[family].setdefault(first, (first, *self._templates(tokens), *lines))
        groups = [_interleave(list(ports.values())) for _, ports in sorted(by_family.items())]
        return tuple(islice(dict.fromkeys(_interleave(groups)), 1024))

    def candidates(self, parent_id: int, child_id: int) -> Iterator[str]:
        relative = self.pair_menu(parent_id, child_id)
        extra = self.empirical.get(f"{parent_id}/{child_id}", ())
        if not extra:
            return iter(relative)
        return iter(dict.fromkeys(_interleave((relative, extra))))

    def ordered_commands(self, graph, host_idx: int, child_id: int) -> Iterator[str]:
        host_id = int(graph.part_ids[host_idx])
        commands = self.candidates(host_id, child_id)
        world = _connector_directions(host_id, self.resources) @ graph.transforms[host_idx, :3, :3].T
        groups: dict[tuple, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
        for cmd in commands:
            port = _receiving_port(cmd, host_id)
            axis = world[port]
            vertical = axis[1] / max(float(np.linalg.norm(axis)), 1e-12)
            direction = 0 if vertical < -0.5 else 2 if vertical > 0.5 else 1
            fields = cmd.split()
            subtype = tuple(fields[:2] if fields[0] in {"stud", "axle"} else fields[:3])
            groups[(direction, subtype)][port].append(cmd)
        yield from _interleave([_interleave(groups[k].values()) for k in sorted(groups)])

    def candidate_actions(self, state, declaration: str, *, exclude: set[str] | None = None) -> Iterator[str]:
        """Yield candidate `<declaration>\\n<host> <command>\\n` strings across all installed hosts."""
        from bricknet.tree import ParseError, parse_node

        catalog = bricknet.load_catalog()
        try:
            part = parse_node(declaration.splitlines()[0], catalog)
        except (ParseError, ValueError):
            return
        host_streams = [
            (f"{i2id(host)} {cmd}\n" for cmd in self.ordered_commands(state.graph, host, part.part_id))
            for host in range(state.depth)
        ]
        for line in _interleave(host_streams):
            action = declaration + line
            if exclude and action in exclude:
                continue
            yield action
