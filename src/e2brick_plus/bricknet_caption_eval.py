"""Score a posed prefix and its feasible continuations with BrickNet's SigLIP 2 evaluator."""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dataset import graph_fingerprint
from .decisions import graph_from_payload
from .semantic import render_graph, scene_bounds
from .thesis_physics import ROOT

MODEL = 'google/siglip2-giant-opt-patch16-384'
REVISION = 'a713301b217d38485fb2204c808367d10bc3cc40'
UPSTREAM = ROOT/'vendor/BrickNet/eval/siglip2.py'
VIEWS = 8


def run_metric(workdir):
    """Run unmodified upstream preprocessing, inference and pooling with pinned weights."""
    flags = ['--images-dir', str(workdir), '--captions-jsonl', str(workdir/'texts.jsonl'),
             '--out', str(workdir/'scores.jsonl'), '--num-workers', '0', '--batch-size', '1']
    subprocess.run([sys.executable, '-m', __name__, *flags], check=True, stdout=sys.stderr,
                   env={**os.environ, 'TOKENIZERS_PARALLELISM':'false'})
    return [json.loads(line) for line in (workdir/'scores.jsonl').read_text().splitlines()]


def attach_caption_scores(report, current, caption, resources, *, metric=run_metric):
    """Attach target-dependent scores to a read-only assessment; preserve checker verdicts."""
    if report['prefix_sha256'] != graph_fingerprint(current):
        raise ValueError('caption assessment belongs to a different build state')
    if report['state'] != 'feasible_candidate':
        return report
    matches = [m for m in report['matches'] if m['state']=='feasible_candidate']
    graphs = {report['prefix_sha256']: current}
    candidate_keys = []
    for match in matches:
        graph = graph_from_payload(match['proposed_graph'])
        key = graph_fingerprint(graph)
        graphs[key] = graph
        candidate_keys.append(key)
    texts = list(dict.fromkeys([report['requirement'], caption]))
    bounds = [scene_bounds(graph, resources) for graph in graphs.values()]
    frame = (np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0))
    with TemporaryDirectory(prefix='bricknet-caption-') as tmp:
        directory = Path(tmp)
        prompts = []
        with tarfile.open(directory/'renders.tar', 'w') as archive:
            for i, graph in enumerate(graphs.values()):
                views = render_graph(graph, resources, directory/f'graph_{i}', VIEWS, camera_bounds=frame)
                for phrase in texts:
                    key = f'prompt_{len(prompts):04d}'
                    prompts.append(dict(id=key,caption=phrase))
                    for j,path in enumerate(views):
                        archive.add(path,arcname=f'{key}/{key}_{j:04d}.png')
        (directory/'texts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in prompts))
        rows = metric(directory)
    if len(rows)!=len(prompts):
        raise ValueError('incomplete BrickNet score output')
    by_state = {}
    graph_keys = list(graphs)
    for i, (row,prompt) in enumerate(zip(rows,prompts)):
        scores = row['scores']
        if (row['prompt_index']!=i or row['prompt_key']!=prompt['id'] or row['caption']!=prompt['caption'].strip()
                or len(scores)!=VIEWS or not all(math.isfinite(x) and 0<=x<=1 for x in scores)
                or row['max_score']!=max(scores)):
            raise ValueError('unexpected BrickNet score output')
        by_state[graph_keys[i//len(texts)],prompt['caption']] = dict(views=scores,max=row['max_score'])
    for match,key in zip(matches,candidate_keys):
        values = {}
        for label,phrase in [('requirement',report['requirement']),('full_caption',caption)]:
            before = by_state[report['prefix_sha256'],phrase]
            after = by_state[key,phrase]
            values[label] = dict(text=phrase,before=before,after=after,delta=after['max']-before['max'])
        match['caption_scores'] = values
    report['caption_evaluator'] = dict(metric='BrickNet SigLIP 2',model=MODEL,revision=REVISION,
        upstream_sha256=hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),renderer='project convex meshes',
        views=VIEWS,camera_bounds_m=[v.tolist() for v in frame],pool='max')
    return report


if __name__=='__main__':
    from huggingface_hub import snapshot_download
    spec = importlib.util.spec_from_file_location('bricknet_official_siglip2', UPSTREAM)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    if official.MODEL_NAME!=MODEL:
        raise RuntimeError('upstream metric changed model')
    official.MODEL_NAME = snapshot_download(MODEL,revision=REVISION,
        allow_patterns=['*.json','*.safetensors','tokenizer.model'])
    official.main()
