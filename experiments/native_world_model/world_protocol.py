"""Cohort-independent protocol and native-run paths."""
import hashlib
from files import ROOT, BASE, read, write

OUT = BASE / "native_world_model"
SEEDS = (0, 1)
QUOTAS = {"fit": 24, "validation": 5, "probe": 8, "donor": 5, "fresh": 6}
ARMS = ("ordinary", "native_menu", "retrieval", "related", "unrelated")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run_key(caption, seed):
    return digest(f"native-world-v1/{seed}/{caption}")
