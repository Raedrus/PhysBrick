"""Fixed-pose BrickNet gravity and connector loads for the thesis development profile."""
import argparse
import json
import os
from pathlib import Path

import bricknet

from .future_mechanics import AppliedLoad, evaluate


ROOT = Path(__file__).resolve().parents[2]


def thesis_profile(root=ROOT):
    registry = root/'data/physical_properties/bricknet_training_cog_v3/checker_profile.json'
    profile = json.loads(registry.read_bytes())
    for key in ('mass_registry', 'com_registry'):
        profile[key] = str((root/profile[key]).resolve())
    return {**profile, 'name':'thesis_connection_loads_v1', 'mechanics_profile':'finite_wrench_v1',
            'articulated_force_capacity_n':.2, 'articulated_moment_capacity_nm':.001,
            'missing_stud_hinge':'legacy', 'capacities':[], 'report_connection_loads':True}


def check(graph, *, load=None, root=ROOT):
    """Use the recorded pose or BrickNet's canonical pose, seated on a horizontal floor."""
    os.environ.setdefault('BRICKNET_DATA', str(root/'data/resources'))
    return evaluate(graph, root/'data/resources', thesis_profile(root), load=load)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('assembly',type=Path,help='LDraw assembly')
    p.add_argument('--body',type=int,help='Zero-based node receiving the external force')
    p.add_argument('--point-m',nargs=3,type=float,help='Load point in the seated SI world frame')
    p.add_argument('--direction',nargs=3,type=float,help='Unit direction in the seated SI world frame')
    p.add_argument('--force-n',type=float,help='Nonnegative force magnitude')
    args = p.parse_args()
    fields = [args.body,args.point_m,args.direction,args.force_n]
    if any(v is not None for v in fields) and any(v is None for v in fields):
        p.error('An external load requires --body, --point-m, --direction and --force-n together')
    load = None if args.body is None else AppliedLoad(args.body,tuple(args.point_m),tuple(args.direction),args.force_n)
    graph = bricknet.parse_ldr(args.assembly.read_text())
    print(json.dumps(check(graph,load=load),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
