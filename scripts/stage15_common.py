"""Stage15 paths and runtime-only provenance; historical stages are read-only."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
os.environ['BRICKNET_DATA'] = str(ROOT / 'data/resources')
os.environ['BRICKNET_CATALOG'] = 'v1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
from e2brick_plus.stage9_io import read, dump, sha


def new_run(kind):
    run = ROOT / 'outputs/stage15' / (kind + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    for name in ('inputs', 'raw', 'features', 'renders', 'source_snapshot'):
        (run / name).mkdir(parents=True)
    return run


def register(run, extra, paths=None):
    if paths is None:
        paths = [*sorted((ROOT / 'src/e2brick_plus').glob('*.py')),
                 ROOT / 'scripts/stage15_common.py', ROOT / 'scripts/prepare_stage15.py',
                 ROOT / 'scripts/train_stage15.py', ROOT / 'scripts/run_stage15.py',
                 ROOT / 'experiments/stage11_v1/protocol.json',
                 ROOT / 'experiments/stage15_v1/protocol.json']
    paths = [Path(p) for p in paths if Path(p).is_file()]
    for p in paths:
        target = run / 'source_snapshot' / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    manifest = {'at_utc': datetime.now(timezone.utc).isoformat(),
                'sources': {str(p): sha(p) for p in paths},
                'inputs': {str(p.relative_to(run)): sha(p) for p in (run / 'inputs').iterdir() if p.is_file()},
                'protected_evaluation_opened': False, **extra}
    dump(run / 'registered_manifest.json', manifest)
    return manifest


def latest(kind, stage=15):
    return Path(read(ROOT / f'outputs/stage{stage}/{kind}_LATEST.json')['run_directory'])


def pointer(kind, run, status):
    dump(ROOT / f'outputs/stage15/{kind}_LATEST.json', {'run_directory': str(run), 'status': status})


def connector():
    return ROOT / 'outputs/stage6/connections_20261114T081336Z/checkpoints/connector_transformer_seed_0.pt'


def parent():
    return latest('MODEL', 11) / 'adapter'


def unchanged(manifest):
    return all(Path(p).is_file() and sha(p) == h for p, h in manifest['sources'].items())


def condition_prompt(g, row, bank, mini, maximum=6):
    import numpy as np
    from e2brick_plus.forest_scaffold import aligned_scaffolds
    from e2brick_plus.adaptive_construction import variable_chunk_prompt
    plans = aligned_scaffolds(g, np.asarray(mini[row['caption']]), bank, row['case']['source_id'],
                             row['case']['group_id'], maximum=1, retrieval_limit=3)
    return variable_chunk_prompt(g, row['caption'], plans[0].graph if plans else None, maximum=maximum)


def write_examples(run, rows):
    (run / 'TRAIN_examples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
