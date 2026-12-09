"""TRAIN episode records, observed-state features, and paired-gain retrieval."""
from collections import Counter
import re
import time

import numpy as np
from bricknet.graph import _part_info

from .adaptive_construction import variable_chunk_prompt
from .dataset import graph_fingerprint
from .interface_generation import exposed_ports

FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed')


def state_features(graph):
    poses = graph.transforms[:, :3, 3] * .0004
    open_ports = exposed_ports(graph)
    count = Counter(_part_info(graph.part_ids[n]).conns[p][0] for n, p in open_ports)
    edge_count = Counter(str(e['family']) for e in graph.edges)
    port_xyz = np.asarray([(graph.transforms[n] @ _part_info(graph.part_ids[n]).frames[p])[:3, 3] * .0004
                           for n, p in open_ports])
    return np.r_[len(graph.part_ids)/48, len(graph.components)/12,
                 np.ptp(poses, axis=0), poses[:, 1].min(), poses[:, 1].max(), bool(open_ports),
                 port_xyz.std(0) if len(port_xyz) else np.zeros(3),
                 [np.log1p(count[k]) for k in FAMILIES], [np.log1p(edge_count[k]) for k in FAMILIES]].tolist()


def words(text):
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def shared_inventory(left, right):
    a, b = Counter(left), Counter(right)
    return (a & b).total() / max(1, (a | b).total())


def features(graph, row, episode, remaining):
    goal = words(row['caption'])
    prior = words(episode['caption'])
    query_geometry = np.asarray(state_features(graph))
    prior_geometry = np.asarray(episode['mechanics'])
    utility = episode['observed_outcome'].get('proxy_change')
    return np.r_[query_geometry, prior_geometry, np.abs(query_geometry-prior_geometry),
                 len(goal & prior)/max(1, len(goal | prior)),
                 episode['observed_checker']['status'] == 'PASS',
                 episode['observed_checker']['status'] == 'FAIL',
                 float(utility or 0), utility is not None,
                 min(remaining, 384)/384, 1., 0., 0.].tolist()  # Earth gravity, no extra load, torque margin missing.


class EpisodeIndex:
    def __init__(self, records, inventories):
        if any(r['split'] != 'TRAIN' or r['origin'] != 'NATURAL_TRAJECTORY' for r in records):
            raise ValueError('experience index accepts registered TRAIN trajectories')
        self.records, self.inventories = records, inventories

    def candidates(self, graph, row, remaining):
        sid, group = row['case']['source_id'], row['case']['group_id']
        inventory = self.inventories.get(sid, graph.part_ids)
        ranking = []
        query_geometry = np.asarray(state_features(graph))
        for record in self.records:
            if record['source_id'] == sid or record['group_id'] == group:
                continue
            if shared_inventory(inventory, record['inventory']) >= .8:
                continue
            x = features(graph, row, record, remaining)
            past_geometry = np.asarray(record['mechanics'])
            goal = x[-9]
            distance = float(np.linalg.norm(query_geometry - past_geometry))
            ranking.append((goal - .2 * distance, record, x))
        return sorted(ranking, key=lambda item: (-item[0], item[1]['id']))


def episode_prompt(graph, caption, episode, maximum):
    prompt = variable_chunk_prompt(graph, caption, None, maximum=maximum)
    if episode is None:
        return prompt
    status = episode['observed_checker']['status']
    outcome = episode['observed_outcome']['termination']
    program = ' / '.join(episode['program'].strip().splitlines()[:2])
    note = f'Prior TRAIN episode. Candidate {program}. Checker {status}. Continuation {outcome}.'
    return prompt.replace('\nSCAFFOLD\nnone\n', '\nSCAFFOLD\n' + note + '\n', 1)


class EpisodeSampler:
    """Native generator with an explicit episode override for paired trials."""
    def __init__(self, decoder, tokenizer, decode, row, *, index=None, mode='none',
                 selected=None, match=None, selector=None, geometry=None, similarity=None):
        self.decoder, self.tokenizer, self.decode, self.row = decoder, tokenizer, decode, row
        self.index, self.mode, self.selected, self.match, self.selector = index, mode, selected, match, selector
        self.geometry, self.similarity, self.remaining = geometry, similarity, 0
        self.site = None

    def __call__(self, graph, row, seed, maximum):
        from bricknet.tree import i2id
        from .geometry_generation import generate_geometry_programs
        from .forest_scaffold import aligned_scaffolds
        tick = time.monotonic()
        episode = self.selected
        rankings = []
        if self.mode in {'learned', 'irrelevant'}:
            candidates = self.index.candidates(graph, row, self.remaining)
            if self.mode == 'irrelevant':
                episode = candidates[-1][1] if candidates else None
            elif candidates:
                shortlist = candidates[:3]
                scores = self.selector([x for _, _, x in shortlist])
                rankings = [(e['id'], float(gain)) for (_, e, _), gain in zip(shortlist, scores)]
                i = int(np.argmax(scores))
                episode = shortlist[i][1] if scores[i] > 0 else None
        prefix = i2id(len(graph.part_ids))
        if self.mode == 'similarity':
            bank, vectors = self.similarity
            plans = aligned_scaffolds(graph, np.asarray(vectors[row['caption']]), bank,
                                      row['case']['source_id'], row['case']['group_id'],
                                      maximum=1, retrieval_limit=3)
            prompt = variable_chunk_prompt(graph, row['caption'], plans[0].graph if plans else None, maximum)
            similarity_source = plans[0].source_id if plans else None
        else:
            prompt = episode_prompt(graph, row['caption'], episode, maximum)
            similarity_source = None
        match_target = None
        if self.match is not None and episode is not None:
            other = episode_prompt(graph, row['caption'], self.match, maximum)
            encode = lambda text: len(self.tokenizer.encode(text + prefix, add_special_tokens=False))
            current = encode(prompt)
            match_target = max(current, encode(other))
            if current < match_target:
                segment, continuation = prompt.rsplit('\nNEXT\n', 1)
                # Verify the complete prompt because BPE can merge the last
                # marker and newline. Preserve the native NEXT delimiter.
                gap = match_target - current
                for n in range(max(1, gap-2), gap+5):
                    padded = segment + ' .' * n + '\nNEXT\n' + continuation
                    if encode(padded) == match_target:
                        prompt = padded
                        break
        if self.site is not None:
            node, port = self.site
            prompt = f'Use observed part {i2id(node)} and connector index {port} as the first attachment.\n' + prompt
        geometry = self.geometry.encode(graph) if self.geometry is not None else None
        duration = time.monotonic()-tick
        samples, meta = generate_geometry_programs(self.decoder, self.tokenizer, geometry,
                                                    prompt + prefix, self.decode, seed)
        for sample in samples:
            sample['text'] = prefix + sample['text']
        meta.update(episode_id=None if episode is None else episode['id'], retrieval_mode=self.mode,
                    prediction=rankings, prompt_match_target=match_target,
                    matching_prompt_length=match_target is None or match_target == meta['prompt_tokens'],
                    state_preparation_seconds=duration, exact_prompt=prompt + prefix,
                    scaffold_source=similarity_source, conditioning_graph=graph_fingerprint(graph))
        return samples, meta
