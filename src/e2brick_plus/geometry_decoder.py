"""Stage15 observed relational geometry and native-layer decoder conditioning.

Feature contract (all arrays are unbatched, with T=N+P): ``nodes[N,163]``
and ``ports[P,156]`` float32; ``positions[T,3]`` and ``rotations[T,3,3]``
float32; ``relation_ids[T,T]`` and ``edge_types[T,T]`` uint8. Relation IDs
are 0=different components, 1=same component, 2=self, 3=node owns port,
4=port belongs to node, 5=ports share owner, 6=forward graph edge,
7=reverse graph edge. Edge types are a five-bit family mask, so multiple
engagements between the same bodies are retained. Nodes precede ports.

Positions/rotations use the first observed body's axes, with the origin
projected onto the fixed Y=0 floor. Gravity, signed collider floor heights,
and local part dimensions are retained. This is not full SE(3) invariance.
No rendered views, reference assembly, caption embeddings or proposed parts
enter this module. Caption text remains in the normal language prompt.

Node channels: Stage6[0:128], relative transform[128:140], collider local
bounds center[140:143], extent[143:146], world floor min/max height[146:148],
RGBA[148:152], log1p typed degrees[152:157], log1p component/body-port/
exposed-port counts[157:160], relative gravity[160:163]. Port channels:
Stage6[0:128], relative transform[128:140], family one-hot[140:145],
connector size[145], polarity[146:149], log1p component size[149], owner
extent[150:153], relative gravity[153:156]. Transform translation and
geometric lengths use 100 LDU units. Transform matrices flatten row-major.
"""
from collections import OrderedDict, defaultdict, deque
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NODE_DIM, PORT_DIM = 163, 156
FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed')
FEATURE_VERSION = 'stage15_geometry_v1'


def _family(connector):
    name = 'stud' if connector[0] in ('stud', 'hole') else connector[0]
    return FAMILIES.index(name)


def _components(graph):
    """Derive components from current edges; never trust stale cached components."""
    neighbors = [set() for _ in graph.part_ids]
    for edge in graph.edges:
        a, b = int(edge['a']), int(edge['b'])
        neighbors[a].add(b)
        neighbors[b].add(a)
    groups, ids = [], np.full(len(neighbors), -1, np.int64)
    for start in range(len(neighbors)):
        if ids[start] >= 0:
            continue
        todo, group = [start], []
        ids[start] = len(groups)
        while todo:
            node = todo.pop()
            group.append(node)
            for other in sorted(neighbors[node]):
                if ids[other] < 0:
                    ids[other] = len(groups)
                    todo.append(other)
        groups.append(sorted(group))
    return groups, ids


def _cover_ports(ports, component_ids, infos, maximum):
    """Round-robin components, then families, then their individual ports.

    This guarantees one port per available component when the cap permits,
    then cycles through connector families within each component. If there
    are more components than the cap, metadata exposes the omitted coverage.
    """
    buckets = defaultdict(lambda: defaultdict(deque))
    for node, port in sorted(ports):
        buckets[int(component_ids[node])][_family(infos[node].conns[port])].append((node, port))
    queues = {}
    for component, families in sorted(buckets.items()):
        q = deque()
        while any(families.values()):
            for family in sorted(families):
                if families[family]:
                    q.append(families[family].popleft())
        queues[component] = q
    result = []
    while len(result) < maximum and any(queues.values()):
        for component in sorted(queues):
            if queues[component] and len(result) < maximum:
                result.append(queues[component].popleft())
    return result


class GeometryFeatures:
    """Frozen Stage6 descriptors plus exact current graph/catalog geometry.

    ``checkpoint=None`` is supported for explicitly unlearned geometry-only
    ablations: the 128 Stage6 channels are zero and metadata records this.
    Missing colliders raise an error rather than inventing geometry. Cached
    arrays are copied on return so a caller cannot alter future examples.
    """
    def __init__(self, checkpoint, resources, maximum_ports=128, cache_size=128):
        if maximum_ports < 0:
            raise ValueError('maximum_ports must be nonnegative')
        from .program_learning import FrozenPartBank
        from .semantic import color_table
        self.bank = FrozenPartBank(checkpoint, 'cpu') if checkpoint is not None else None
        self.resources = Path(resources)
        self.maximum_ports = int(maximum_ports)
        if cache_size < 0:
            raise ValueError('cache_size must be nonnegative')
        self.cache_size = int(cache_size)
        self.palette = color_table(str(self.resources))
        self.cache = OrderedDict()

    def encode(self, graph):
        import bricknet
        from bricknet.graph import _part_info
        from .dataset import graph_fingerprint
        from .interface_generation import exposed_ports
        from .physics_bricknet import collider_geometry
        digest = graph_fingerprint(graph)
        if digest in self.cache:
            self.cache.move_to_end(digest)
            return self._copy(self.cache[digest])
        n = len(graph.part_ids)
        if not n:
            raise ValueError('geometry memory requires at least one observed part')
        transforms = np.asarray(graph.transforms, np.float64)
        if transforms.shape != (n, 4, 4) or not np.isfinite(transforms).all():
            raise ValueError('invalid observed transforms')
        infos = [_part_info(int(pid)) for pid in graph.part_ids]
        groups, components = _components(graph)
        exposed = exposed_ports(graph)
        ports = _cover_ports(exposed, components, infos, self.maximum_ports)
        exposed_count = np.zeros(n, int)
        for node, _ in exposed:
            exposed_count[node] += 1
        frame = np.eye(4)
        frame[:3, :3] = transforms[0, :3, :3]
        frame[:3, 3] = transforms[0, :3, 3]
        frame[1, 3] = 0.  # preserve the fixed floor rather than centering height
        inverse = np.linalg.inv(frame)
        gravity = inverse[:3, :3] @ np.array([0., 1., 0.])
        poses = inverse[None] @ transforms
        poses[:, :3, 3] /= 100.
        degrees = np.zeros((n, 5), np.float32)
        for edge in graph.edges:
            family = FAMILIES.index(str(edge['family']))
            degrees[int(edge['a']), family] += 1
            degrees[int(edge['b']), family] += 1
        catalog = bricknet.load_catalog()
        nodes, sizes = [], []
        node_keys = [(int(pid), 0) for pid, info in zip(graph.part_ids, infos) if len(info.conns)]
        embeddings = iter(self.bank.get(node_keys) if self.bank else [np.zeros(128)] * len(node_keys))
        for i, (pid, info, transform) in enumerate(zip(graph.part_ids, infos, transforms)):
            vertices, _ = collider_geometry(str(self.resources / 'cvx' / (catalog.id_to_stem[pid] + '.cvx.obj')))
            lower, upper = vertices.min(0), vertices.max(0)
            size = (upper - lower) / 100.
            sizes.append(size)
            world = vertices @ transform[:3, :3].T + transform[:3, 3]
            heights = np.array([-world[:, 1].max(), -world[:, 1].min()]) / 100.
            embedding = next(embeddings) if len(info.conns) else np.zeros(128)
            if np.shape(embedding) != (128,):
                raise ValueError('Stage6 connector embedding must have width 128')
            rgba = self.palette.get(int(graph.colors[i]), {'rgba': [.5, .5, .5, 1.]})['rgba']
            counts = np.log1p([len(groups[components[i]]), len(info.conns), exposed_count[i]])
            nodes.append(np.r_[embedding, poses[i, :3].ravel(), (lower + upper) / 200.,
                               size, heights, rgba, np.log1p(degrees[i]), counts, gravity])
        pkeys = [(int(graph.part_ids[node]), port) for node, port in ports]
        pemb = self.bank.get(pkeys) if self.bank else [np.zeros(128)] * len(pkeys)
        port_rows, port_poses = [], []
        for (node, port), embedding in zip(ports, pemb):
            connector = infos[node].conns[port]
            pose = inverse @ transforms[node] @ infos[node].frames[port]
            pose[:3, 3] /= 100.
            port_poses.append(pose)
            family = np.eye(5)[_family(connector)]
            polarity = [float(connector[2] == value) for value in (None, 'in', 'on')]
            port_rows.append(np.r_[embedding, pose[:3].ravel(), family, float(connector[4]) / 100.,
                                  polarity, np.log1p(len(groups[components[node]])), sizes[node], gravity])
        all_poses = np.concatenate([poses, np.asarray(port_poses).reshape(-1, 4, 4)])
        owners = list(range(n)) + [node for node, _ in ports]
        token_components = components[owners]
        relations = (token_components[:, None] == token_components[None]).astype(np.uint8)
        np.fill_diagonal(relations, 2)
        edge_types = np.zeros_like(relations)
        for i, (node, _) in enumerate(ports, n):
            relations[node, i], relations[i, node] = 3, 4
            for j, (other, _) in enumerate(ports, n):
                if i != j and node == other:
                    relations[i, j] = 5
        for edge in graph.edges:
            a, b = int(edge['a']), int(edge['b'])
            relations[a, b], relations[b, a] = 6, 7
            bit = 1 << FAMILIES.index(str(edge['family']))
            edge_types[a, b] |= bit
            edge_types[b, a] |= bit
        result = {
            'nodes': np.asarray(nodes, np.float32).reshape(n, NODE_DIM),
            'ports': np.asarray(port_rows, np.float32).reshape(-1, PORT_DIM),
            'positions': all_poses[:, :3, 3].astype(np.float32),
            'rotations': all_poses[:, :3, :3].astype(np.float32),
            'relation_ids': relations, 'edge_types': edge_types,
            'graph_sha256': digest, 'node_ids': list(range(n)), 'port_ids': [list(p) for p in ports],
            'component_ids': components.tolist(), 'total_exposed_ports': len(exposed),
            'selected_exposed_ports': len(ports), 'feature_version': FEATURE_VERSION,
            'stage6_embedding': 'frozen' if self.bank else 'zero_ablation',
            'port_coverage': {'components_available': sorted({int(components[a]) for a, _ in exposed}),
                              'components_selected': sorted({int(components[a]) for a, _ in ports}),
                              'families_available': sorted({_family(infos[a].conns[b]) for a, b in exposed}),
                              'families_selected': sorted({_family(infos[a].conns[b]) for a, b in ports})},
            'frame': {'origin_and_axes_world': frame.tolist(), 'gravity_relative': gravity.tolist(),
                      'floor': 'world Y=0; LDraw +Y points down', 'length_unit': '100 LDU',
                      'reference': 'first observed body axes; first origin projected onto floor'},
        }
        if self.cache_size:
            self.cache[digest] = result
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return self._copy(result)

    @staticmethod
    def _copy(features):
        import copy
        return {key: value.copy() if isinstance(value, np.ndarray) else copy.deepcopy(value)
                for key, value in features.items()}


class RelationalBlock(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads, self.width = heads, width
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.relation = nn.Embedding(8, heads)
        self.edge = nn.Embedding(32, heads)
        self.relative = nn.Sequential(nn.Linear(13, width), nn.SiLU(), nn.Linear(width, heads))
        self.output = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))

    def forward(self, hidden, relation_ids, edge_types, relative):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(self.norm(hidden)).reshape(batch, length, 3, self.heads, width // self.heads).unbind(2)
        bias = self.relation(relation_ids) + self.edge(edge_types) + self.relative(relative)
        read = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                             attn_mask=bias.permute(2, 0, 1)[None], dropout_p=0.)
        hidden = hidden + self.output(read.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.mlp(hidden)


class GeometryMemoryEncoder(nn.Module):
    """Return differentiable memory[1,N+P,width], with no text positions."""
    def __init__(self, width=128, layers=2):
        super().__init__()
        if width <= 0 or width % 4 or layers < 1:
            raise ValueError('width must be positive/divisible by four; layers must be positive')
        self.width, self.layers = width, layers
        self.nodes = nn.Sequential(nn.LayerNorm(NODE_DIM), nn.Linear(NODE_DIM, width))
        self.ports = nn.Sequential(nn.LayerNorm(PORT_DIM), nn.Linear(PORT_DIM, width))
        self.kind = nn.Parameter(torch.zeros(2, width))
        self.blocks = nn.ModuleList([RelationalBlock(width) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)

    def forward(self, features):
        device = self.kind.device
        tensor = lambda key: torch.as_tensor(features[key], dtype=torch.float32, device=device)
        nodes, ports = tensor('nodes'), tensor('ports')
        if nodes.ndim != 2 or nodes.shape[1] != NODE_DIM or ports.ndim != 2 or ports.shape[1] != PORT_DIM:
            raise ValueError('invalid geometry descriptor dimensions')
        hidden = torch.cat([self.nodes(nodes) + self.kind[0], self.ports(ports) + self.kind[1]])[None]
        if not hidden.shape[1]:
            raise ValueError('empty geometry memory')
        positions, rotations = tensor('positions'), tensor('rotations')
        # Pair geometry is computed on demand, never stored per example.
        delta = positions[None] - positions[:, None]
        displacement = torch.einsum('iab,ijb->ija', rotations.transpose(-1, -2), delta)
        rotation = torch.einsum('iab,jbc->ijac', rotations.transpose(-1, -2), rotations).flatten(-2)
        relative = torch.cat([displacement, delta.norm(dim=-1, keepdim=True), rotation], -1)
        relation_ids = torch.as_tensor(features['relation_ids'], dtype=torch.long, device=device)
        edge_types = torch.as_tensor(features['edge_types'], dtype=torch.long, device=device)
        for block in self.blocks:
            hidden = block(hidden, relation_ids, edge_types, relative)
        return self.norm(hidden)


class GeometryReader(nn.Module):
    """Per-layer scalar gate with an explicit residual amplitude contract.

    New readers normalize projected memory to unit RMS per token, then scale
    by that token's detached native hidden RMS and tanh(gate). All normalization
    arithmetic is FP32; epsilon is added to mean square before sqrt/rsqrt.
    This controls the global channel norm, including any outlier channels; it
    does not promise equal per-channel changes or eliminate BF16 rounding.
    ``legacy`` reproduces the original unnormalized smoke checkpoint reader.
    """
    def __init__(self, hidden_size, width, residual_scaling='relative_rms', rms_epsilon=1e-12):
        super().__init__()
        if residual_scaling not in ('relative_rms', 'legacy'):
            raise ValueError('unknown geometry residual scaling mode')
        if not np.isfinite(rms_epsilon) or rms_epsilon <= 0:
            raise ValueError('rms_epsilon must be positive and finite')
        self.residual_scaling, self.rms_epsilon = residual_scaling, float(rms_epsilon)
        self.query = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        self.attention = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.output = nn.Linear(width, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.last_statistics = None
        # Optional diagnostics are off during ordinary training/generation.
        self.track_quantization = False

    def forward(self, hidden, memory):
        if memory is None:
            self.last_statistics = None
            return hidden
        if memory.ndim != 3 or memory.shape[0] not in (1, hidden.shape[0]):
            raise ValueError('memory must be [1 or batch,tokens,width]')
        query = self.query(hidden.float())
        memory = memory.expand(hidden.shape[0], -1, -1)
        read, _ = self.attention(query, memory, memory, need_weights=False)
        projected = self.output(read).float()
        projected_square_mean = projected.square().mean(-1, keepdim=True)
        hidden_square = hidden.detach().float().square()
        hidden_square_mean = hidden_square.mean(-1, keepdim=True)
        hidden_scale = (hidden_square_mean + self.rms_epsilon).sqrt()
        if self.residual_scaling == 'relative_rms':
            projected_direction = projected * torch.rsqrt(projected_square_mean + self.rms_epsilon)
            residual = projected_direction * hidden_scale * self.gate.tanh()
        else:
            residual = projected * self.gate.tanh()
        # Scalar tensors only: diagnostics retain neither activation graphs nor
        # full hidden/memory arrays, and trigger no GPU-to-CPU synchronization.
        self.last_statistics = {'residual_rms': residual.detach().square().mean().sqrt(),
                                'hidden_rms': hidden_square_mean.mean().sqrt(),
                                'read_rms': read.detach().square().mean().sqrt(),
                                'projected_rms': projected_square_mean.detach().mean().sqrt(),
                                'hidden_token_rms_mean': hidden_scale.mean(),
                                'hidden_token_rms_max': hidden_scale.max(),
                                'hidden_peak_to_rms_max': (hidden_square.amax(-1, keepdim=True) /
                                                           (hidden_square_mean + self.rms_epsilon)).sqrt().max()}
        result = hidden + residual.to(hidden.dtype)
        if self.track_quantization:
            actual = result.detach().float() - hidden.detach().float()
            self.last_statistics.update(actual_residual_rms=actual.square().mean().sqrt(),
                                        changed_fraction=(actual != 0).float().mean())
        return result


class GeometryDecoder(nn.Module):
    """Native Qwen3 block hooks with explicit recompute-safe memory kwargs.

    Hooks read memory from the *current native block call's kwargs*. Native
    non-reentrant checkpointing captures those kwargs for backward, even
    after another decoder forward. There is no mutable current-memory slot
    and no detach. Calling with memory=None therefore needs no reset.
    Construct after attaching LoRA; save only new adapter/geometry weights.
    """
    def __init__(self, language_model, injection_layers=4, width=128, encoder_layers=2,
                 residual_scaling='relative_rms', rms_epsilon=1e-12):
        super().__init__()
        self.language_model = language_model
        self.width, self.encoder_layers = width, encoder_layers
        self.residual_scaling, self.rms_epsilon = residual_scaling, float(rms_epsilon)
        blocks = self.core.model.layers
        depth = len(blocks)
        if isinstance(injection_layers, int):
            if not 1 <= injection_layers <= depth:
                raise ValueError('injection layer count outside native depth')
            indices = [depth - 1] if injection_layers == 1 else np.linspace(0, depth - 1, injection_layers).round().astype(int).tolist()
        else:
            indices = list(injection_layers)
            if not indices or sorted(set(indices)) != indices or min(indices) < 0 or max(indices) >= depth:
                raise ValueError('injection indices must be unique, sorted and in native depth')
        self.injection_indices = indices
        device = next(self.core.parameters()).device
        self.encoder = GeometryMemoryEncoder(width, encoder_layers).to(device)
        self.readers = nn.ModuleList([GeometryReader(self.core.config.hidden_size, width, residual_scaling, rms_epsilon)
                                      for _ in indices]).to(device)
        self._hook_handles = []
        for index, reader in zip(indices, self.readers):
            if getattr(blocks[index], '_stage15_geometry_attached', False):
                raise ValueError('native block already has a geometry reader')
            blocks[index]._stage15_geometry_attached = True
            def hook(module, args, kwargs, output, reader=reader):
                memory = kwargs.get('geometry_memory')
                if isinstance(output, tuple):
                    return (reader(output[0], memory), *output[1:])
                return reader(output, memory)
            self._hook_handles.append(blocks[index].register_forward_hook(hook, with_kwargs=True))
        for name, parameter in self.language_model.named_parameters():
            if 'lora_' not in name:
                parameter.requires_grad_(False)

    @property
    def core(self):
        return self.language_model.get_base_model() if hasattr(self.language_model, 'get_base_model') else self.language_model

    def memory(self, features):
        return self.encoder(features) if features is not None else None

    def geometry_parameters(self):
        yield from self.encoder.parameters()
        yield from self.readers.parameters()

    def set_lora_trainable(self, enabled):
        for name, parameter in self.language_model.named_parameters():
            parameter.requires_grad_(bool(enabled) and 'lora_' in name)

    def geometry_state_dict(self):
        return {'encoder': self.encoder.state_dict(), 'readers': self.readers.state_dict()}

    def branch_statistics(self):
        result = []
        for index, reader in zip(self.injection_indices, self.readers):
            row = {'layer': index, 'gate': float(reader.gate.detach()), 'gate_tanh': float(reader.gate.detach().tanh()),
                   'residual_scaling': reader.residual_scaling}
            if reader.last_statistics is not None:
                row.update({key: float(value) for key, value in reader.last_statistics.items()})
                row['relative_residual_rms'] = row['residual_rms'] / max(row['hidden_rms'], 1e-12)
            result.append(row)
        return result

    def load_geometry_state_dict(self, state):
        self.encoder.load_state_dict(state['encoder'], strict=True)
        self.readers.load_state_dict(state['readers'], strict=True)

    def geometry_config(self):
        return {'feature_version': FEATURE_VERSION, 'width': self.width, 'encoder_layers': self.encoder_layers,
                'injection_layers': len(self.injection_indices), 'injection_indices': self.injection_indices,
                'native_depth': len(self.core.model.layers), 'hidden_size': self.core.config.hidden_size,
                'node_dim': NODE_DIM, 'port_dim': PORT_DIM, 'soft_tokens': 0,
                'residual_scaling': self.residual_scaling, 'rms_epsilon': self.rms_epsilon}

    def forward(self, input_ids, memory=None, past_key_values=None, use_cache=False, start=None, **kwargs):
        if use_cache and self.training and getattr(self.core.model, 'gradient_checkpointing', False):
            raise ValueError('cached training is incompatible with gradient checkpointing')
        result = self.core.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache,
                                 geometry_memory=memory, **kwargs)
        hidden = result.last_hidden_state
        if start is not None:
            hidden = hidden[:, start:-1]
        elif use_cache:
            hidden = hidden[:, -1:]
        return SimpleNamespace(logits=self.core.lm_head(hidden), past_key_values=result.past_key_values)


def save_geometry_decoder(decoder, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'geometry_config.json').write_text(json.dumps(decoder.geometry_config(), indent=2) + '\n')
    torch.save(decoder.geometry_state_dict(), directory / 'geometry.pt')
    if hasattr(decoder.language_model, 'peft_config'):
        decoder.language_model.save_pretrained(directory / 'adapter')


def load_geometry_decoder(root, parent_adapter, checkpoint=None, train=False, seed=15,
                          injection_layers=4, width=128, encoder_layers=2, lora=True,
                          residual_scaling='relative_rms', rms_epsilon=1e-12):
    from peft import PeftModel, LoraConfig, get_peft_model
    from .prefix_decoder import load_decoder
    torch.manual_seed(seed)
    model, tok = load_decoder(root, parent_adapter)
    config = None
    if checkpoint:
        checkpoint = Path(checkpoint)
        config = json.loads((checkpoint / 'geometry_config.json').read_text())
        if config['feature_version'] != FEATURE_VERSION or config['node_dim'] != NODE_DIM or config['port_dim'] != PORT_DIM:
            raise ValueError('incompatible saved geometry feature contract')
        if config['native_depth'] != len(model.model.layers) or config['hidden_size'] != model.config.hidden_size:
            raise ValueError('saved geometry model does not match native parent architecture')
        injection_layers, width, encoder_layers = config['injection_indices'], config['width'], config['encoder_layers']
        # Historical smoke files predate amplitude normalization. Missing mode
        # explicitly means legacy, preventing a silent change on restoration.
        residual_scaling = config.get('residual_scaling', 'legacy')
        rms_epsilon = config.get('rms_epsilon', 1e-12)
    if checkpoint and (checkpoint / 'adapter').is_dir():
        model = PeftModel.from_pretrained(model, checkpoint / 'adapter', is_trainable=train, local_files_only=True)
        if not train:
            model = model.merge_and_unload()
    elif train and lora:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0., bias='none', task_type='CAUSAL_LM',
                              target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    decoder = GeometryDecoder(model, injection_layers, width, encoder_layers, residual_scaling, rms_epsilon)
    if checkpoint:
        decoder.load_geometry_state_dict(torch.load(checkpoint / 'geometry.pt', map_location=next(model.parameters()).device, weights_only=True))
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        # Warmup is geometry-only. Caller explicitly enables new LoRA later.
        decoder.set_lora_trainable(False)
        decoder.train()
    else:
        decoder.eval()
        decoder.requires_grad_(False)
    return decoder, tok


def supervised_logits(decoder, tok, text, target, features):
    prefix = tok.encode(text, add_special_tokens=False)
    ids = tok.encode(text + target, add_special_tokens=False)
    if not prefix or ids[:len(prefix)] != prefix:
        raise ValueError('prompt must be nonempty and end on a tokenizer boundary')
    token = torch.as_tensor([ids], device=next(decoder.core.parameters()).device)
    result = decoder(token, memory=decoder.memory(features), start=len(prefix) - 1)
    return result.logits[0].float(), token[0, len(prefix):]
