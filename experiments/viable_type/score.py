"""Rank a family's proposed pairs with a type-level viable-placement scorer."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


def logits(x, head):
    z = (x[:,head['columns']] - head['mean']) / head['scale']
    return np.clip(z, -6., 6.) @ head['weights'] + head['intercept']


def type_features(x, ids, factors):
    groups = defaultdict(list)
    for j, t in enumerate(ids):
        groups[t].append(j)
    if x.shape != (len(ids), 65) or not np.isfinite(x).all():
        raise ValueError('Expected aligned, finite, 65-column placement features.')
    placement = logits(x, factors['continuation'])
    # All raw type descriptors and the two-score semantic logit are constant per group.
    rows = []
    representatives = [indexes[0] for indexes in groups.values()]
    semantics = logits(x[representatives], factors['semantic'])
    for indexes, semantic in zip(groups.values(), semantics, strict=True):
        rep = indexes[0]
        local = np.sort(placement[indexes])
        row = np.r_[x[rep,:21], x[rep,63], semantic, local[-1], local[-3:].mean(),
                    local.mean(), np.log1p(len(indexes))]
        rows.append(row)
    return groups, np.asarray(rows), placement


def rank_family(x, ids, model):
    if not ids:
        if len(x):
            raise ValueError('Missing type IDs.')
        return []
    groups, rows, placement = type_features(x, ids, model['factors'])
    type_logp = -np.logaddexp(0., -logits(rows, model['type_head']))
    scores = np.empty(len(ids))
    for lp, indexes in zip(type_logp, groups.values(), strict=True):
        indexes = np.asarray(indexes)
        order = indexes[np.argsort(-placement[indexes], kind='stable')]
        a = placement[order]
        # Conditional first-hit weights for placements ordered best first.
        # Normalizing partitions the type's total score across its placements.
        log_failure = -np.logaddexp(0., a)
        log_survival = np.r_[0., np.cumsum(log_failure[:-1])]
        log_weight = -np.logaddexp(0., -a) + log_survival
        scores[order] = lp + log_weight - np.logaddexp.reduce(log_weight)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite viability ranking score.')
    return np.argsort(-scores, kind='stable').tolist()


def main():
    parser = argparse.ArgumentParser()
    for field in ('model','features','offers','output'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    output = {}
    with np.load(args.features, allow_pickle=False) as arrays, gzip.open(args.offers,'rt') as offers:
        for line in offers:
            row = json.loads(line)
            q = row['id']
            if q in output:
                raise ValueError('Duplicate query')
            ids = [(a['f'], a['fc']) for a in row['pairs']]
            output[q] = rank_family(arrays[q], ids, model)
        assert set(output)==set(arrays.files)
    args.output.write_text(json.dumps(output,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
