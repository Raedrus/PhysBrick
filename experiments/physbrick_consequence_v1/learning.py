"""Keep the optional fit and evaluation commands behind the registered TRAIN gate."""

from run import verify_registration
from week2 import read


def require_open_gate(out):
    verify_registration(out)
    path = out / "counts.json"
    if not path.is_file():
        raise SystemExit("Complete P2 labels and the P3 TRAIN gate first.")
    gates = read(path)["gates"]
    if not all(gates.values()):
        failed = ", ".join(name for name, passed in gates.items() if not passed)
        raise SystemExit(f"P3 TRAIN gate closed ({failed}). Fit and evaluation are inactive for this run.")
    raise SystemExit("This archived branch run ended before fitting. An open-gate run requires its registered fit and evaluator.")


fit = require_open_gate
evaluate = require_open_gate
