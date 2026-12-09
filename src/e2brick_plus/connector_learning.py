"""Geometry/language connector inference without family/subtype input labels."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed', 'incompatible')
KIND_TO_CLASS = {0: 0, 2: 1, 5: 2, 4: 3, 3: 4}
PORT_DIM = 17
GEOMETRY_DIM = 29
MOTION_DIM = 99


def is_novel_part(stem):
    return int(hashlib.sha256(('stage6_part:'+stem).encode()).hexdigest()[:8], 16) % 10 == 0


@lru_cache(maxsize=100000)
def heldout_pair(a, b, catalog_size=14583):
    code = min(a, b)*catalog_size+max(a, b)
    return int(hashlib.sha256(('stage6_pair:'+str(code)).encode()).hexdigest()[:8], 16) % 5 == 0


def mating_class(a, b):
    from bricknet.core import _STUD_MATES, _AXLE_MATES
    ka, sa, pa = a[:3]
    kb, sb, pb = b[:3]
    if {ka, kb} == {'stud', 'hole'} and tuple(sorted((sa, sb))) in _STUD_MATES:
        return 0
    if ka == kb == 'axle' and tuple(sorted((sa, sb))) in _AXLE_MATES:
        return 2
    if ka == kb and ka in ('hinge', 'ball', 'fixed') and sa == sb and {pa, pb} == {'in', 'on'}:
        return FAMILIES.index(ka)
    return 5


def geometry_descriptor(path):
    path = Path(path)
    if not path.is_file():
        return np.zeros(GEOMETRY_DIM, np.float32)
    vertices = np.array([[float(v) for v in line.split()[1:4]] for line in path.read_text().splitlines() if line.startswith('v ')])
    if not len(vertices):
        return np.zeros(GEOMETRY_DIM, np.float32)
    vertices = np.unique(vertices, axis=0)/100
    covariance = np.cov(vertices.T) if len(vertices) > 1 else np.zeros((3, 3))
    return np.r_[vertices.mean(0), np.ptp(vertices, axis=0),
        covariance[np.triu_indices(3)], np.quantile(vertices, [0, .25, .5, .75, 1], axis=0).ravel(),
        np.log1p(len(vertices))/10, 1.].astype(np.float32)


def port_features(part_id, connector_id, cap=16):
    from bricknet.graph import _part_info
    info = _part_info(int(part_id))
    if not 0 <= connector_id < len(info.conns):
        raise ValueError('connector index outside catalog')
    distance = np.linalg.norm(info.frames[:, :3, 3]-info.frames[connector_id, :3, 3], axis=1)
    order = [connector_id]+[int(i) for i in np.argsort(distance, kind='stable') if i != connector_id][:cap-1]
    values, mask = np.zeros((cap, PORT_DIM), np.float32), np.zeros(cap, bool)
    for slot, index in enumerate(order):
        frame = info.frames[index, :3].copy()
        frame[:, 3] /= 100
        connector = info.conns[index]
        polarity = [float(connector[2] == p) for p in (None, 'in', 'on')]
        values[slot] = [*frame.ravel(), connector[4]/100, *polarity, float(index == connector_id)]
        mask[slot] = True
    return values, mask


class PartConnectorEncoder(nn.Module):
    def __init__(self, body_dim, width=128, heads=4, layers=2, dropout=.1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(body_dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width))
        self.port = nn.Linear(PORT_DIM, width)
        layer = nn.TransformerEncoderLayer(width, heads, width*2, dropout, batch_first=True,
                                          activation='gelu', norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.Linear(width*3, width), nn.LayerNorm(width), nn.SiLU())

    def forward(self, body, ports, mask):
        b = self.body(body)
        h = self.transformer(self.port(ports)+b[:, None], src_key_padding_mask=~mask)
        pooled = (h*mask[..., None]).sum(1)/mask.sum(1, keepdim=True).clamp(min=1)
        return self.output(torch.cat([b, h[:, 0], pooled], -1))


class ConnectorNetwork(nn.Module):
    def __init__(self, body_dim, architecture='connector_transformer', width=128, heads=4,
                 port_layers=2, pair_layers=2, dropout=.1):
        super().__init__()
        self.architecture = architecture
        if architecture == 'connector_transformer':
            self.encoder = PartConnectorEncoder(body_dim, width, heads, port_layers, dropout)
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
            self.roles = nn.Embedding(2, width)
            layer = nn.TransformerEncoderLayer(width, heads, width*2, dropout, batch_first=True,
                                              activation='gelu', norm_first=True)
            self.pair = nn.TransformerEncoder(layer, pair_layers, enable_nested_tensor=False)
            self.hidden = nn.Sequential(nn.Linear(width*3, 256), nn.SiLU(), nn.LayerNorm(256))
        elif architecture == 'information_matched_mlp':
            size = 2*(body_dim+16*PORT_DIM+16)
            self.hidden = nn.Sequential(nn.Linear(size, 256), nn.LayerNorm(256), nn.SiLU(),
                                        nn.Linear(256, 256), nn.SiLU())
        else:
            raise ValueError('unknown architecture')
        self.family = nn.Linear(256, len(FAMILIES))
        self.motion = nn.Linear(256, 5*MOTION_DIM)

    def forward(self, body_a, ports_a, mask_a, body_b, ports_b, mask_b):
        if self.architecture == 'connector_transformer':
            a, b = self.encoder(body_a, ports_a, mask_a), self.encoder(body_b, ports_b, mask_b)
            tokens = torch.stack([a+self.roles.weight[0], b+self.roles.weight[1]], 1)
            tokens = torch.cat([self.cls.expand(len(a), -1, -1), tokens], 1)
            h = self.pair(tokens)
            hidden = self.hidden(h.flatten(1))
        else:
            hidden = self.hidden(torch.cat([body_a, ports_a.flatten(1), mask_a.float(),
                                           body_b, ports_b.flatten(1), mask_b.float()], -1))
        return self.family(hidden), self.motion(hidden).reshape(-1, 5, MOTION_DIM)


def motion_targets(kind, yaw, flip, rot):
    family = KIND_TO_CLASS[int(kind)]
    angle = float(rot[0]) if family == 2 else float(yaw)
    yaw_bin = round((angle % (2*math.pi))/(2*math.pi)*24) % 24
    ball = [round((float(a) % (2*math.pi))/(2*math.pi)*24) % 24 for a in rot]
    return family, yaw_bin, int(flip), float(yaw)/20 if family == 2 else 0., ball


def connector_loss(family_logits, motion, labels, yaw, flip, slide, ball, class_weights):
    loss = F.cross_entropy(family_logits, labels, weight=class_weights)
    valid = labels < 5
    if not valid.any():
        return loss, {'family': float(loss.detach()), 'pose': 0.}
    m, y = motion[valid, labels[valid]], labels[valid]
    terms = []
    mask = y < 3
    if mask.any():
        terms.append(F.cross_entropy(m[mask, :24], yaw[valid][mask]))
    mask = (y == 1) | (y == 2)
    if mask.any():
        terms.append(F.cross_entropy(m[mask, 24:26], flip[valid][mask]))
    mask = y == 2
    if mask.any():
        terms.append(F.smooth_l1_loss(m[mask, 26], slide[valid][mask]))
    mask = y == 3
    if mask.any():
        for axis in range(3):
            terms.append(F.cross_entropy(m[mask, 27+axis*24:51+axis*24], ball[valid][mask, axis]))
    pose = torch.stack(terms).mean() if terms else m.sum()*0
    return loss+.35*pose, {'family': float(loss.detach()), 'pose': float(pose.detach())}


class ConnectorFeatureStore:
    def __init__(self, directory):
        directory = Path(directory)
        self.body = np.load(directory/'body_features.npy', mmap_mode='r')
        self.ports = np.load(directory/'port_features.npy', mmap_mode='r')
        self.mask = np.load(directory/'port_masks.npy', mmap_mode='r')
        self.port_keys = np.load(directory/'port_keys.npy')
        self.lookup = {tuple(map(int, key)): i for i, key in enumerate(self.port_keys)}

    def tensors(self, endpoint_a, endpoint_b, device):
        a, b = np.asarray(endpoint_a), np.asarray(endpoint_b)
        return (torch.as_tensor(np.asarray(self.body[self.port_keys[a, 0]]), device=device),
                torch.as_tensor(np.asarray(self.ports[a]), device=device),
                torch.as_tensor(np.asarray(self.mask[a]), device=device),
                torch.as_tensor(np.asarray(self.body[self.port_keys[b, 0]]), device=device),
                torch.as_tensor(np.asarray(self.ports[b]), device=device),
                torch.as_tensor(np.asarray(self.mask[b]), device=device))
