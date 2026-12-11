# PhysBrick research snapshot

The [frozen DPOP release](../README.md#frozen-dpop-release) provides the caption-to-CAD generator and the pinned inference environment. The code below accompanies the [results snapshot](../results/README.md) and the [ICML draft](../paper/icml2027_physbrick/main.tex).

| Research area | Source |
| --- | --- |
| OPSD collection and post-training | [Collector](../experiments/physbrick_opsd/collect_round.py), [exact-prefix teacher](../src/e2brick_plus/opsd/teacher.py), [trainer](../src/e2brick_plus/opsd/trainer.py), [campaign controller](../experiments/physbrick_opsd/run_training_campaign.py), [evaluation](../experiments/physbrick_opsd/eval_suite.py) |
| Assembly and upright release | [Table assembly and release checks](../experiments/physbrick_opsd/diagnostic/support_release.py), [vehicle pilot](../experiments/physbrick_opsd/diagnostic/vehicle_pilot.py), [release-aware collection](../experiments/physbrick_opsd/diagnostic/release_collect.py), [training gate](../experiments/physbrick_opsd/diagnostic/release_yield.py) |
| Stock BrickNet 4B | [Holdout sampling](../experiments/physbrick_opsd/diagnostic/table3_holdout.py), [scoring and rendering](../experiments/physbrick_opsd/diagnostic/table3_outputs.py), [regeneration](../experiments/physbrick_opsd/diagnostic/release_regenerate.py) |
| Experience pilots | [Controlled consequence study](../experiments/physbrick_consequence_v1/run.py), [larger assemblies](../experiments/physbrick_large_assembly_v1/large.py) |
| Registered DPOP evidence | [Confirmation protocol](progress/2026-12-09-physbrick-confirmation-protocol.md), [runners and frozen hashes](../experiments/physbrick_week3), [saved-results recovery](../experiments/physbrick_week3_recovery) |

Run from the repo root with the Linux Python 3.11 [research environment](../requirements-stage4.lock) in `.venv_stage4`. The [runtime bundle](../runtime_bundle/README.md) installs the release's BrickNet resources, centre-of-gravity registry, mass v2 registry, and DPOP weights. The [OPSD profile](../data/physical_properties/opsd_checker_profile_v1.json) additionally reads the research mass v3 registry at `data/physical_properties/catalog_masses_v3.json` (SHA-256 `10b488e54c3b75539d20a0b5766122fd99d4ef4ee4c14b552aa122e03648f168`). The [expansion code](../src/e2brick_plus/opsd/mass_expansion.py) records how it was derived.

Replay, collection, and training use the input paths and hashes declared by their runners. Obtain the research registries, matched checkpoints, and any approved enrollment, cached score, or trace inputs from the research checkout. The research archive also supplies the archived CAD witnesses consumed by `tests_research/test_opsd_table_release.py`. The released BrickNet v0.1.0 checker and renderer are separate inputs for the Table 3 audit. Their expected interfaces and paths are in [the runner](../experiments/physbrick_opsd/diagnostic/table3_outputs.py).

With the model-independent CAD assets, the registered manifest inputs, and the authorized regression witnesses installed, run the research suite and the seven-piece chassis replay from the repo root.

```bash
bash experiments/physbrick_opsd/run.sh -m pytest -q tests tests_research
bash experiments/physbrick_opsd/diagnostic/run_vehicle_pilot.sh \
  --chassis-only --out outputs/physbrick_chassis_check
```

The checkout includes the wheel geometry helpers used by those diagnostics. Their alignment tests and thresholds are carried over from the original assembly-planner and axle experiments.
