"""Semantic goal, relational assembly and ordered-program outcome representation."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .connector_learning import ConnectorNetwork, ConnectorFeatureStore, port_features

NODE_DIM, EDGE_DIM, CONTEXT_DIM = 152, 14, 19
FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed')


def controller_family(name):
    return {'single_first': 0, 'program_first': 1, 'program_visual': 2,
            'program_joint': 3, 'program_joint_paired': 4,
            'program_transformer': 3, 'program_mlp': 3}.get(name, 5)


def augment_context(features, controller, remaining_steps, remaining_checks):
    result = dict(features)
    result['program_context'] = {'controller_family': controller_family(controller),
        'remaining_decisions': int(remaining_steps), 'remaining_checker_requests': int(remaining_checks)}
    return result


def _checkpoint_asset(path):
    """Resolve project outputs recorded by checkpoints before the project was moved."""
    path = Path(path)
    if path.is_absolute():
        for parent in path.parents:
            if parent.name.casefold() == 'e2brick+':
                relative = path.relative_to(parent)
                if relative.parts and relative.parts[0] == 'outputs':
                    return Path(__file__).resolve().parents[2] / relative
    return path


class FrozenPartBank:
    def __init__(self, checkpoint, device='cpu'):
        checkpoint = _checkpoint_asset(checkpoint)
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model = ConnectorNetwork(**saved['model_args']).to(device)
        model.load_state_dict(saved['state_dict'])
        self.encoder = model.encoder.eval()
        self.store = ConnectorFeatureStore(_checkpoint_asset(saved['data_directory']))
        self.device, self.cache = device, {}
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def get(self, keys):
        missing = sorted(set(keys)-self.cache.keys())
        for start in range(0, len(missing), 256):
            batch = missing[start:start+256]
            ports, mask = zip(*(port_features(*k) for k in batch))
            bodies = np.asarray(self.store.body[[pid for pid, _ in batch]])
            with torch.inference_mode():
                encoded = self.encoder(torch.as_tensor(bodies, device=self.device),
                    torch.as_tensor(np.asarray(ports), device=self.device),
                    torch.as_tensor(np.asarray(mask), device=self.device)).cpu().numpy()
            self.cache.update(zip(batch, encoded))
        return [self.cache[key] for key in keys]


class ProgramFeatureEncoder:
    def __init__(self, bank, palette, caption_vectors, cap=32, event_cap=8):
        self.bank, self.palette, self.caption_vectors = bank, palette, caption_vectors
        self.cap, self.event_cap = cap, event_cap

    @staticmethod
    def part_keys(graph):
        selected = [0]*len(graph['part_ids'])
        seen = set()
        for edge in graph['edges']:
            for node, port in [(edge['a'], edge['a_conn']), (edge['b'], edge['b_conn'])]:
                if node not in seen:
                    selected[node] = port
                    seen.add(node)
        return list(zip(graph['part_ids'], selected))

    def encode(self, f):
        cap = self.cap
        nodes = np.zeros((2*cap, NODE_DIM), np.float32)
        mask = np.zeros(2*cap, bool)
        edges = np.zeros((2*cap, 2*cap, EDGE_DIM), np.float32)
        retained = f['retained_part_count']
        for role, key in enumerate(('observed_parent', 'candidate_endpoint')):
            graph = f[key]
            if len(graph['part_ids']) > cap:
                raise ValueError('graph exceeds the registered batch padding')
            keys = self.part_keys(graph)
            embeddings = self.bank.get(keys)
            degrees = np.zeros((len(keys), 5), np.float32)
            for e in graph['edges']:
                family = FAMILIES.index(e['family'])
                degrees[e['a'], family] += 1
                degrees[e['b'], family] += 1
                yaw = e['rot'][0] if e['family'] == 'axle' else e['yaw']
                slide = e['yaw']/20 if e['family'] == 'axle' else 0
                value = np.zeros(EDGE_DIM, np.float32)
                value[family] = 1
                value[6:] = [np.cos(yaw), np.sin(yaw), slide, float(e['flip']), *np.asarray(e['rot'])/np.pi, 1.]
                a, b = role*cap+e['a'], role*cap+e['b']
                edges[a, b] = value
                value = value.copy()
                value[-1] = -1
                edges[b, a] = value
            for i, (embedding, pose, color) in enumerate(zip(embeddings, graph['transforms'], graph['colors'])):
                pose = np.asarray(pose, np.float32)[:3].copy()
                pose[:, 3] /= 100
                rgba = self.palette.get(color, {'rgba': [.5, .5, .5, 1.]})['rgba']
                nodes[role*cap+i] = np.r_[embedding, pose.ravel(), rgba,
                    [float(role == 0), float(role == 1), float(i < retained)], np.log1p(degrees[i])]
                mask[role*cap+i] = True
        for i in range(retained):
            edges[i, cap+i, 5] = edges[cap+i, i, 5] = 1
        events, kinds = [], []
        for i in range(len(f['observed_parent']['part_ids'])-1, retained-1, -1):
            events.append(i)
            kinds.append(0)
        for i in range(retained, len(f['candidate_endpoint']['part_ids'])):
            events.append(cap+i)
            kinds.append(1)
        if len(events) > self.event_cap:
            raise ValueError('program exceeds registered event padding')
        event_indices = np.zeros(self.event_cap, np.int64)
        event_kind = np.zeros(self.event_cap, np.int64)
        event_mask = np.zeros(self.event_cap, bool)
        event_indices[:len(events)], event_kind[:len(events)], event_mask[:len(events)] = events, kinds, True
        context = f['program_context']
        selector = np.eye(6, dtype=np.float32)[context['controller_family']]
        checks = f['observed_candidate_checks']
        util = [c['capacity_multiplier'] for c in checks if c['capacity_multiplier'] is not None]
        last = checks[-1] if checks else {}
        visual = f['observed_visual_logits']
        values = [context['remaining_decisions']/6, context['remaining_checker_requests']/240,
            f['remaining_program_steps']/2, len(f['observed_parent']['part_ids'])/32,
            f['added_part_count']/4, (len(f['observed_parent']['part_ids'])-retained)/4,
            len(checks)/8, max(util, default=0), (last.get('ground_contacts') or 0)/100,
            (last.get('body_contacts') or 0)/100, visual[0]/10, visual[1]/10, f['caption_retrieval_score']]
        return (nodes, edges, mask, event_indices, event_kind, event_mask,
                np.asarray(self.caption_vectors[f['caption']], np.float32), np.r_[selector, values].astype(np.float32))


class ProgramNetwork(nn.Module):
    def __init__(self, architecture='program_transformer', width=128, heads=4, layers=2,
                 dropout=.1, cap=32, event_cap=8):
        super().__init__()
        self.architecture = architecture
        if architecture == 'program_transformer':
            self.node = nn.Linear(NODE_DIM, width)
            self.edge = nn.Sequential(nn.Linear(EDGE_DIM, width), nn.SiLU(), nn.Linear(width, width))
            self.updates = nn.ModuleList([nn.Sequential(nn.Linear(width*3, width), nn.SiLU(), nn.LayerNorm(width)) for _ in range(2)])
            self.event_kind = nn.Embedding(2, width)
            self.event_position = nn.Embedding(event_cap, width)
            self.caption = nn.Linear(384, width)
            self.context = nn.Linear(CONTEXT_DIM, width)
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
            self.roles = nn.Embedding(5, width)
            layer = nn.TransformerEncoderLayer(width, heads, width*2, dropout,
                batch_first=True, activation='gelu', norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))
        elif architecture == 'program_mlp':
            # The MLP receives the same graph, semantic and ordered-event tensors.
            size = 2*cap*NODE_DIM+(2*cap)**2*EDGE_DIM+2*cap+event_cap*3+384+CONTEXT_DIM
            self.network = nn.Sequential(nn.Linear(size, 64), nn.LayerNorm(64), nn.SiLU(),
                                         nn.Linear(64, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 4))
        else:
            raise ValueError('unknown program architecture')

    def forward(self, nodes, edges, mask, event_indices, event_kinds, event_mask, caption, context):
        if self.architecture == 'program_mlp':
            tensors = [nodes, edges, mask, event_indices, event_kinds, event_mask, caption, context]
            return self.network(torch.cat([v.float().flatten(1) for v in tensors], 1))
        h = F.silu(self.node(nodes))*mask[..., None]
        adjacency = edges[..., :6].sum(-1).clamp(max=1)
        degree = adjacency.sum(-1, keepdim=True).clamp(min=1)
        edge_h = (self.edge(edges)*adjacency[..., None]).sum(2)/degree
        for update in self.updates:
            h = (h+update(torch.cat([h, adjacency@h/degree, edge_h], -1)))*mask[..., None]
        batch = torch.arange(len(h), device=h.device)[:, None]
        ordered = h[batch, event_indices]+self.event_kind(event_kinds)
        ordered = ordered+self.event_position(torch.arange(ordered.shape[1], device=h.device))[None]
        tokens = torch.cat([self.cls.expand(len(h), -1, -1), self.caption(caption)[:, None],
                            self.context(context)[:, None], h, ordered], 1)
        roles = [0, 1, 2]+[3]*h.shape[1]+[4]*ordered.shape[1]
        tokens = tokens+self.roles(torch.tensor(roles, device=h.device))[None]
        padding = torch.cat([torch.zeros(len(h), 3, device=h.device, dtype=torch.bool), ~mask, ~event_mask], 1)
        result = self.transformer(tokens, src_key_padding_mask=padding)
        return self.head(result[:, 0])


def program_predictions(output, normalization):
    array = output.detach().float().cpu().numpy()
    result = np.c_[1/(1+np.exp(-np.clip(array[:, 0], -40, 40))),
                   np.maximum(0, np.expm1(np.clip(array[:, 1:3], 0, 8))),
                   array[:, 3]*normalization['goal_std']+normalization['goal_mean']]
    return result


class ProgramEnsemble:
    def __init__(self, run, architecture, root, device='cpu'):
        import json
        from .semantic import color_table
        self.root, self.device, self.members = Path(root), device, []
        run = Path(run)
        self.captions = json.loads((run/'caption_vectors.json').read_text())
        self.palette = color_table(str(self.root/'data/resources'))
        for seed in range(3):
            saved = torch.load(run/'checkpoints'/f'{architecture}_seed_{seed}.pt', map_location=device, weights_only=True)
            model = ProgramNetwork(**saved['model_args']).to(device)
            model.load_state_dict(saved['state_dict'])
            bank = FrozenPartBank(saved['encoder_checkpoint'], device)
            encoder = ProgramFeatureEncoder(bank, self.palette, self.captions, cap=saved['model_args']['cap'])
            self.members.append((model.eval(), encoder, saved['normalization']))

    def add_captions(self, captions, vectors):
        self.captions.update({c: v.tolist() for c, v in zip(captions, vectors)})

    def predict(self, features):
        from .goal_evaluator import joint_selection_score
        predictions = []
        for model, encoder, norm in self.members:
            rows = [encoder.encode(f) for f in features]
            inputs = [torch.as_tensor(np.stack([r[i] for r in rows]), device=self.device) for i in range(8)]
            with torch.inference_mode():
                predictions.append(program_predictions(model(*inputs), norm))
        prediction = np.mean(predictions, axis=0)
        return prediction, joint_selection_score(prediction)
