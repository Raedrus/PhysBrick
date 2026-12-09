"""Try two authored cantilevers using the project's equilibrium solver."""

from e2brick_plus.physics import verify_equilibrium
from e2brick_plus.physics_fixtures import cantilever


def main():
    for lever_m, expected in ((0.02, "PASS"), (0.04, "FAIL")):
        model, _ = cantilever(lever=lever_m)
        receipt = verify_equilibrium(**model)
        status = receipt["status"]
        print(f"{lever_m * 100:.0f} cm cantilever: {status}")
        if status != expected:
            raise RuntimeError(f"Expected {expected}, got {status}: {receipt}")


if __name__ == "__main__":
    main()
