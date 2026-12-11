"""Independent geometry (Convex-Subhull SAT) and stability (BrickBench PyBullet) judges."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import bricknet
import numpy as np
import pybullet as pb
from scipy.spatial import ConvexHull, QhullError

from ..backend import realize_graph
from ..mass_properties import load_part_centres, resolve_mass
from ..physics_bricknet import LDRAW_TO_SI, LDU_M, SUPPORTED_CENTRES
from .geometry import DEFAULT_RESOURCES, reseat_transforms
from .physics import load_opsd_profile


@lru_cache(maxsize=2048)
def _part_subhulls(cvx_path: str) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Parse .cvx.obj into per-object convex hulls: (vertices, face_normals, edge_dirs)."""
    groups: list[list[list[float]]] = []
    current: list[list[float]] = []
    for line in Path(cvx_path).read_text().splitlines():
        if line.startswith("o ") and current:
            groups.append(current)
            current = []
        elif line.startswith("v "):
            current.append([float(x) for x in line.split()[1:4]])
    if current:
        groups.append(current)

    hulls = []
    for raw in groups:
        pts = np.unique(np.asarray(raw, dtype=float), axis=0)
        if len(pts) < 3:
            hulls.append((pts, np.empty((0, 3)), np.empty((0, 3))))
            continue
        center = pts.mean(axis=0)
        _, singular, axes = np.linalg.svd(pts - center, full_matrices=False)
        rank = int(np.sum(singular > max(float(singular[0]), 1.0) * 1e-7))
        uniq_n: list[np.ndarray] = []
        uniq_e: list[np.ndarray] = []
        if rank >= 3:
            try:
                hull = ConvexHull(pts)
                verts = pts[hull.vertices]
                for n in hull.equations[:, :3]:
                    norm = np.linalg.norm(n)
                    if norm < 1e-12:
                        continue
                    n = n / norm
                    if not any(abs(float(n @ u)) > 1.0 - 1e-6 for u in uniq_n):
                        uniq_n.append(n)
                edges_set: set[tuple[int, int]] = set()
                for tri in hull.simplices:
                    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        edges_set.add((min(int(a), int(b)), max(int(a), int(b))))
                for a, b in edges_set:
                    d = pts[b] - pts[a]
                    norm = np.linalg.norm(d)
                    if norm < 1e-12:
                        continue
                    d = d / norm
                    if not any(abs(float(d @ u)) > 1.0 - 1e-6 for u in uniq_e):
                        uniq_e.append(d)
                hulls.append((
                    verts,
                    np.asarray(uniq_n, dtype=float) if uniq_n else np.empty((0, 3)),
                    np.asarray(uniq_e, dtype=float) if uniq_e else np.empty((0, 3)),
                ))
                continue
            except QhullError:
                pass
        if rank >= 2:
            # Coplanar polygon: plane normal is a separating axis, and 2D perimeter gives edge directions & in-plane normals.
            plane_n = axes[2] / max(float(np.linalg.norm(axes[2])), 1e-12)
            uniq_n.append(plane_n)
            try:
                hull2d = ConvexHull((pts - center) @ axes[:2].T)
                perim = hull2d.vertices
                verts = pts[perim]
                for idx in range(len(perim)):
                    a, b = perim[idx], perim[(idx + 1) % len(perim)]
                    d = pts[b] - pts[a]
                    norm = np.linalg.norm(d)
                    if norm > 1e-12:
                        d = d / norm
                        if not any(abs(float(d @ u)) > 1.0 - 1e-6 for u in uniq_e):
                            uniq_e.append(d)
                        in_plane_n = np.cross(d, plane_n)
                        in_plane_n /= max(float(np.linalg.norm(in_plane_n)), 1e-12)
                        if not any(abs(float(in_plane_n @ u)) > 1.0 - 1e-6 for u in uniq_n):
                            uniq_n.append(in_plane_n)
                hulls.append((
                    verts,
                    np.asarray(uniq_n, dtype=float),
                    np.asarray(uniq_e, dtype=float) if uniq_e else np.empty((0, 3)),
                ))
                continue
            except QhullError:
                pass
        hulls.append((pts, np.asarray(uniq_n, dtype=float) if uniq_n else np.empty((0, 3)), np.empty((0, 3))))
    return tuple(hulls)


def _sat_penetration(
    va: np.ndarray, na: np.ndarray, ea: np.ndarray,
    vb: np.ndarray, nb: np.ndarray, eb: np.ndarray,
) -> float:
    """Exact 3D Separating Axis Theorem penetration depth between two convex polytopes."""
    if len(va) == 0 or len(vb) == 0:
        return 0.0
    axes = []
    if len(na):
        axes.append(na)
    if len(nb):
        axes.append(nb)
    if len(ea) and len(eb):
        cross = np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)
        norms = np.linalg.norm(cross, axis=1)
        valid = norms > 1e-8
        if valid.any():
            axes.append(cross[valid] / norms[valid, None])
    if not axes:
        axes.append(np.eye(3, dtype=float))
    all_axes = np.vstack(axes)
    proj_a = va @ all_axes.T
    proj_b = vb @ all_axes.T
    min_a, max_a = proj_a.min(axis=0), proj_a.max(axis=0)
    min_b, max_b = proj_b.min(axis=0), proj_b.max(axis=0)
    overlaps = np.minimum(max_a, max_b) - np.maximum(min_a, min_b)
    min_overlap = float(overlaps.min())
    return max(0.0, min_overlap)


def sat_collision_judge(
    graph,
    resources: Path = DEFAULT_RESOURCES,
    *,
    tau_ldu: float = 1.0,
) -> dict[str, Any]:
    """Independent pure-NumPy/SciPy 3D convex-subhull SAT collision judge (zero PyBullet)."""
    mats = graph.transforms
    if mats is None:
        pose, mats = realize_graph(graph)
        if mats is None:
            return {"status": "UNKNOWN", "reason": pose.reason, "judge": "independent_convex_sat"}

    cat = bricknet.load_catalog()
    fixed_pairs = {
        tuple(sorted((int(e["a"]), int(e["b"]))))
        for e in graph.edges
        if str(e["family"]) == "fixed"
    }

    part_hulls = []
    part_aabbs = []
    seen_poses: dict[tuple[int, bytes], int] = {}
    for i, (pid, mat) in enumerate(zip(graph.part_ids, mats)):
        key = (int(pid), np.asarray(mat, dtype=np.float64).tobytes())
        if key in seen_poses:
            return {
                "status": "FAIL",
                "reason": "coincident_duplicate_part",
                "parts": [seen_poses[key], i],
                "max_penetration_ldu": float("inf"),
                "judge": "independent_convex_sat",
            }
        seen_poses[key] = i
        cvx_path = Path(resources) / "cvx" / f"{cat.id_to_stem[pid]}.cvx.obj"
        if not cvx_path.is_file():
            return {"status": "UNKNOWN", "reason": "missing_collider", "judge": "independent_convex_sat"}
        R, t = mat[:3, :3], mat[:3, 3]
        transformed = []
        lo_all, hi_all = [], []
        for verts, normals, edges in _part_subhulls(str(cvx_path)):
            wv = verts @ R.T + t
            wn = normals @ R.T if len(normals) else normals
            we = edges @ R.T if len(edges) else edges
            lo, hi = wv.min(axis=0), wv.max(axis=0)
            lo_all.append(lo)
            hi_all.append(hi)
            transformed.append((wv, wn, we, lo, hi))
        part_hulls.append(transformed)
        part_aabbs.append((np.min(lo_all, axis=0), np.max(hi_all, axis=0)))

    max_pen = 0.0
    worst_pair = None
    n = len(graph.part_ids)
    for a in range(n):
        loa, hia = part_aabbs[a]
        for b in range(a + 1, n):
            if (a, b) in fixed_pairs:
                continue
            lob, hib = part_aabbs[b]
            if np.any(hia <= lob) or np.any(hib <= loa):
                continue
            for va, na, ea, sub_loa, sub_hia in part_hulls[a]:
                for vb, nb, eb, sub_lob, sub_hib in part_hulls[b]:
                    if np.any(sub_hia <= sub_lob) or np.any(sub_hib <= sub_loa):
                        continue
                    pen = _sat_penetration(va, na, ea, vb, nb, eb)
                    if pen > max_pen:
                        max_pen = pen
                        worst_pair = [a, b]
                    if pen > tau_ldu:
                        return {
                            "status": "FAIL",
                            "reason": "sat_collision",
                            "parts": [a, b],
                            "max_penetration_ldu": float(pen),
                            "tau_ldu": float(tau_ldu),
                            "judge": "independent_convex_sat",
                        }

    return {
        "status": "PASS",
        "reason": "sat_clear",
        "max_penetration_ldu": float(max_pen),
        "worst_pair": worst_pair,
        "tau_ldu": float(tau_ldu),
        "judge": "independent_convex_sat",
    }


def _rotmat_to_quat_xyzw(m: np.ndarray) -> tuple[float, float, float, float]:
    xx, yy, zz = m[0, 0], m[1, 1], m[2, 2]
    trace = xx + yy + zz
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    if xx > yy and xx > zz:
        s = math.sqrt(1.0 + xx - yy - zz) * 2.0
        return (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    if yy > zz:
        s = math.sqrt(1.0 + yy - xx - zz) * 2.0
        return ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    s = math.sqrt(1.0 + zz - xx - yy) * 2.0
    return ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)


def _quat_to_rotmat(q: tuple[float, float, float, float]) -> np.ndarray:
    return np.asarray(pb.getMatrixFromQuaternion(q), dtype=float).reshape(3, 3)


def pybullet_stability_judge(
    graph,
    profile: dict[str, Any] | None = None,
    resources: Path = DEFAULT_RESOURCES,
    *,
    sim_seconds: float = 2.0,
    hz: int = 240,
    max_disp_ldu: float = 3.0,
    friction: float = 1.0,
) -> dict[str, Any]:
    """Independent BrickBench-style PyBullet rigid-body stability check (isolated DIRECT client).

    Connected components are simulated as rigid bodies resting on a horizontal floor at z=0
    with high friction and zero restitution. Stability holds if no collider vertex moves
    more than `max_disp_ldu` LDU (default 3.0 LDU = 1.2 mm).
    """
    profile = load_opsd_profile() if profile is None else profile
    mats = graph.transforms
    if mats is None:
        pose, mats = realize_graph(graph)
        if mats is None:
            return {"status": "UNKNOWN", "reason": pose.reason, "judge": "brickbench_pybullet"}

    try:
        mats, _ = reseat_transforms(graph.part_ids, mats, resources)
    except (OSError, ValueError):
        return {"status": "UNKNOWN", "reason": "missing_geometry", "judge": "brickbench_pybullet"}

    cat = bricknet.load_catalog()
    stems, coords, statuses, _ = load_part_centres(profile["com_registry"])

    part_masses: list[float] = []
    part_coms_si: list[np.ndarray] = []
    part_verts_si: list[np.ndarray] = []
    part_cvx_paths: list[str] = []
    part_si_poses: list[tuple[np.ndarray, np.ndarray]] = []

    from ..physics_bricknet import collider_geometry

    for i, (pid, mat) in enumerate(zip(graph.part_ids, mats)):
        stem = cat.id_to_stem[pid]
        if pid >= len(stems) or stems[pid] != stem or statuses[pid] not in SUPPORTED_CENTRES:
            return {"status": "UNKNOWN", "reason": "com_requires_review", "stem": stem, "judge": "brickbench_pybullet"}
        cvx_path = Path(resources) / "cvx" / f"{stem}.cvx.obj"
        if not cvx_path.is_file():
            return {"status": "UNKNOWN", "reason": "missing_geometry", "stem": stem, "judge": "brickbench_pybullet"}
        verts_ldu, _ = collider_geometry(str(cvx_path))
        lo, hi = verts_ldu.min(0), verts_ldu.max(0)
        vol = float(np.prod((hi - lo) * LDU_M))
        mass, _ = resolve_mass(stem, vol, profile)
        if mass is None:
            return {"status": "UNKNOWN", "reason": "no_verified_catalog_mass", "stem": stem, "judge": "brickbench_pybullet"}
        local_com = coords[pid]
        world_com_si = (LDRAW_TO_SI @ (mat[:3, :3] @ local_com + mat[:3, 3])) * LDU_M
        world_verts_si = ((verts_ldu @ mat[:3, :3].T + mat[:3, 3]) @ LDRAW_TO_SI.T) * LDU_M
        si_rot = LDRAW_TO_SI @ mat[:3, :3]
        si_pos = (LDRAW_TO_SI @ mat[:3, 3]) * LDU_M
        part_masses.append(float(mass))
        part_coms_si.append(world_com_si)
        part_verts_si.append(world_verts_si)
        part_cvx_paths.append(str(cvx_path))
        part_si_poses.append((si_pos, si_rot))

    # Seat lowest SI z exactly at 0.0
    min_z = min(float(v[:, 2].min()) for v in part_verts_si)
    z_shift = np.array([0.0, 0.0, -min_z], dtype=float)
    part_coms_si = [c + z_shift for c in part_coms_si]
    part_verts_si = [v + z_shift for v in part_verts_si]
    part_si_poses = [(p + z_shift, r) for p, r in part_si_poses]

    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0.0, 0.0, -float(profile["gravity_m_s2"]), physicsClientId=cid)
        pb.setTimeStep(1.0 / hz, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSolverIterations=100, restitutionVelocityThreshold=0.0, physicsClientId=cid)

        plane_shape = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=cid)
        plane_body = pb.createMultiBody(0.0, plane_shape, physicsClientId=cid)
        pb.changeDynamics(plane_body, -1, lateralFriction=friction, restitution=0.0, physicsClientId=cid)

        comp_records = []
        for comp in graph.components:
            indices = list(comp)
            total_mass = sum(part_masses[i] for i in indices)
            comp_com = sum(part_masses[i] * part_coms_si[i] for i in indices) / total_mass

            # Compute conservative diagonal inertia tensor in SI (kg*m^2) using AABB + parallel axis
            ixx = iyy = izz = 0.0
            frame_pos = []
            frame_orn = []
            for i in indices:
                m = part_masses[i]
                ext = part_verts_si[i].max(0) - part_verts_si[i].min(0)
                ext = np.maximum(ext, 0.002)
                d = part_coms_si[i] - comp_com
                ixx += m * ((ext[1] ** 2 + ext[2] ** 2) / 12.0 + d[1] ** 2 + d[2] ** 2)
                iyy += m * ((ext[0] ** 2 + ext[2] ** 2) / 12.0 + d[0] ** 2 + d[2] ** 2)
                izz += m * ((ext[0] ** 2 + ext[1] ** 2) / 12.0 + d[0] ** 2 + d[1] ** 2)
                si_pos, si_rot = part_si_poses[i]
                frame_pos.append((si_pos - comp_com).tolist())
                frame_orn.append(_rotmat_to_quat_xyzw(si_rot))

            shape = pb.createCollisionShapeArray(
                shapeTypes=[pb.GEOM_MESH] * len(indices),
                fileNames=[part_cvx_paths[i] for i in indices],
                meshScales=[[LDU_M, LDU_M, LDU_M]] * len(indices),
                collisionFramePositions=frame_pos,
                collisionFrameOrientations=frame_orn,
                physicsClientId=cid,
            )
            body = pb.createMultiBody(
                baseMass=total_mass,
                baseCollisionShapeIndex=shape,
                basePosition=comp_com.tolist(),
                baseOrientation=[0.0, 0.0, 0.0, 1.0],
                baseInertialFramePosition=[0.0, 0.0, 0.0],
                baseInertialFrameOrientation=[0.0, 0.0, 0.0, 1.0],
                physicsClientId=cid,
            )
            pb.changeDynamics(
                body,
                -1,
                localInertiaDiagonal=[max(ixx, 1e-9), max(iyy, 1e-9), max(izz, 1e-9)],
                lateralFriction=friction,
                restitution=0.0,
                linearDamping=0.04,
                angularDamping=0.04,
                physicsClientId=cid,
            )
            comp_records.append((body, comp_com, np.vstack([part_verts_si[i] for i in indices])))

        steps = int(round(sim_seconds * hz))
        for _ in range(steps):
            pb.stepSimulation(physicsClientId=cid)

        worst_disp_ldu = 0.0
        worst_tilt_deg = 0.0
        for body, init_com, init_verts_si in comp_records:
            pos, orn = pb.getBasePositionAndOrientation(body, physicsClientId=cid)
            pos_arr = np.asarray(pos, dtype=float)
            rot_arr = _quat_to_rotmat(orn)
            final_verts = (init_verts_si - init_com) @ rot_arr.T + pos_arr
            disp_ldu = float(np.linalg.norm(final_verts - init_verts_si, axis=1).max()) / LDU_M
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(rot_arr[2, 2])))))
            worst_disp_ldu = max(worst_disp_ldu, disp_disp := disp_ldu)
            worst_tilt_deg = max(worst_tilt_deg, tilt_deg)
    finally:
        pb.disconnect(cid)

    passed = worst_disp_ldu <= max_disp_ldu
    return {
        "status": "PASS" if passed else "FAIL",
        "reason": "pybullet_stable" if passed else "pybullet_collapsed_or_tipped",
        "max_disp_ldu": float(worst_disp_ldu),
        "max_tilt_deg": float(worst_tilt_deg),
        "threshold_ldu": float(max_disp_ldu),
        "judge": "brickbench_pybullet",
    }
