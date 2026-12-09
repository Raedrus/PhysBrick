# PhysBrick

PhysBrick builds a digital LEGO assembly from a text caption. BrickNet proposes the next placement. The controller checks geometry and static equilibrium for the assembly after that placement. Mixed DPOP learns preferences from checked training attempts. An optional recipe bank proposes previously checked moves that the controller checks again on the new assembly.

## Start with the CPU example

From the repo root with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python examples/physics_demo.py
.venv/bin/python -m pytest -q
```

The authored example uses a synthetic two-body cantilever. The 2 cm case passes and the 4 cm case fails under the declared joint limits. It exercises the same equilibrium solver used during generation and needs no model weights, CAD downloads, or research data.

## Where to develop

| Area | Entry point |
| --- | --- |
| Geometry and load checks | [Framed geometry](experiments/framed_experience/world.py), [checker interface](src/e2brick_plus/thesis_physics.py), [equilibrium solver](src/e2brick_plus/future_mechanics.py) |
| Caption-to-CAD generation | [Generation CLI](experiments/briconstrain_20261207/generate.py), [decoder](experiments/briconstrain_20261207/decoding.py), [checked controller](experiments/briconstrain_20261207/controller.py) |
| Experience learning | [Preference pair construction](experiments/physbrick_week2/stage21_build_dataset.py), [Mixed DPOP training](experiments/physbrick_week2/stage23b_train_mid.py) |
| Saved procedure reuse | [Procedure bank](experiments/briconstrain_20261207/procedure_bank.py), [checked retrieval](experiments/briconstrain_20261207/checked_memory.py) |
| Research evaluation | [Confirmation runners](experiments/physbrick_week3), [two-view scoring](experiments/briconstrain_20261207/visual_scores.py) |

## Research environment and assets

The research launcher runs from the repo root and uses a Python 3.11 environment named `.venv_stage4`. [requirements-stage4.lock](requirements-stage4.lock) describes the original Linux CUDA 12.8 setup. The core Python package and the pinned [BrickNet source](vendor/BrickNet) are installed with relative paths.

The frozen generator uses `dpop_mixed_mid` at update 150, with four proposal draws at the empty start and two on later steps.

For caption generation, provision the BrickNet model snapshots, per-part colliders, and the required physical property tables. Catalogue mode uses attachment tables and joint profiles. Recipe retrieval also needs the checked procedure bank. To reproduce the frozen candidate, use its Mixed DPOP adapter with the registered BrickNet reference. Rendering and scoring require LDraw resources and the pinned visual model snapshots.

The confirmation runners expect the exact paths and hashes in [the frozen manifest](experiments/physbrick_week3/week3_common.py). Those inputs and the registered evaluation cohort belong to the research checkout. Use an authored or approved development fixture when testing changes in this repo. The CPU example above is the supported clean-clone check.

BrickNet is vendored at commit `c7e039ba6ef0e984cc47f94295dcf117524fe924`. Its [MIT license](vendor/BrickNet/LICENSE) applies to that dependency.
