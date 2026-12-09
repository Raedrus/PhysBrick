"""Activate this study's evidence-backed registry for every arm and keep earlier profiles frozen."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PROPERTIES=ROOT/'outputs/thesis_physics/port_reuse/properties'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def activate(checker):
    receipt=json.loads((PROPERTIES/'registry_receipt.json').read_text())
    path=PROPERTIES/'catalog_masses.json'
    assert digest(path)==receipt['mass_sha256']
    assert digest(Path(checker.PROFILE['com_registry']))==receipt['com_sha256']
    checker.PROFILE=dict(checker.PROFILE,mass_registry=str(path.resolve()))
    return receipt
