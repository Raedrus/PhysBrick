"""Frozen caption retrieval and reference-free visual assessment."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


def local_model(root, repo):
    records = json.loads((Path(root)/'data/models/REGISTERED_REVISIONS.json').read_text())
    record = next(r for r in records if r['repo_id'] == repo)
    return Path(root)/'data/models'/repo.replace('/', '--')/record['revision']


def sentence_embeddings(root, sentences, device='cuda'):
    import torch
    from transformers import AutoModel, AutoTokenizer
    directory = local_model(root, 'sentence-transformers/all-MiniLM-L6-v2')
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).to(device).eval()
    embeddings = []
    for start in range(0, len(sentences), 32):
        inputs = tokenizer(sentences[start:start+32], padding=True, truncation=True,
                           max_length=256, return_tensors='pt').to(device)
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs['attention_mask'][..., None]
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        embeddings.append(pooled.cpu().numpy())
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(embeddings)


@lru_cache(maxsize=2)
def color_table(resource_root):
    colors = {}
    for line in (Path(resource_root)/'ldraw/LDConfig.ldr').read_text(errors='replace').splitlines():
        match = re.search(r'!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+#(\w{6})', line)
        if match:
            name, code, value = match.groups()
            alpha = re.search(r'ALPHA\s+(\d+)', line)
            colors[int(code)] = {'name': name.lower().replace('_', ' '),
                'rgba': [int(value[i:i+2], 16)/255 for i in (0, 2, 4)] +
                        [int(alpha.group(1))/255 if alpha else 1.0]}
    return colors


@lru_cache(maxsize=2048)
def convex_visual_mesh(path):
    """Collider OBJ faces are placeholders: reconstruct each object's hull.

    The official collision kernel also consumes per-object vertex clouds, not
    the OBJ face list. Rendering that face list directly produces broken shards.
    """
    from scipy.spatial import ConvexHull
    groups, current = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith('o ') and current:
            groups.append(np.asarray(current, float))
            current = []
        elif line.startswith('v '):
            current.append([float(x) for x in line.split()[1:4]])
    if current:
        groups.append(np.asarray(current, float))
    vertices, triangles = [], []
    offset = 0
    for points in groups:
        points = np.unique(points, axis=0)
        center = points.mean(0)
        _, singular, axes = np.linalg.svd(points-center, full_matrices=False)
        rank = int(np.sum(singular > max(singular[0], 1)*1e-9))
        if rank >= 3:
            faces = ConvexHull(points).simplices
        elif rank == 2:
            perimeter = ConvexHull((points-center)@axes[:2].T).vertices
            faces = np.asarray([[perimeter[0], perimeter[j], perimeter[j+1]]
                                for j in range(1, len(perimeter)-1)])
        else:
            # A line/point has no visual surface. Keep all area-bearing hulls.
            faces = []
        for triangle in faces:
            triangle = triangle.copy()
            xyz = points[triangle]
            if np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])@(xyz.mean(0)-center) < 0:
                triangle[1], triangle[2] = triangle[2], triangle[1]
            triangles.append(triangle+offset)
        vertices.extend(points)
        offset += len(points)
    return np.asarray(vertices, float), np.asarray(triangles, np.int32)


def explicit_color_coverage(caption, colors, resource_root):
    """Simple named-color constraints, independent of image/text score."""
    basic = ('black', 'white', 'red', 'blue', 'green', 'yellow', 'orange', 'pink',
             'purple', 'brown', 'tan', 'gray', 'grey')
    required = {c.replace('grey', 'gray') for c in basic if re.search(r'\b'+c+r'\b', caption.lower())}
    table = color_table(str(resource_root))
    present = {c.replace('grey', 'gray') for code in colors for c in basic
               if c in table.get(code, {}).get('name', '').split()}
    return {'required': sorted(required), 'observed': sorted(present),
            'coverage': len(required & present)/len(required) if required else None,
            'interpretation': 'basic color presence proxy; not a spatial or full-caption judgment'}


def scene_bounds(graph, resource_root):
    """World bounds in the renderer's z-up frame, in metres."""
    import bricknet
    from .physics_bricknet import LDU_M
    catalog = bricknet.load_catalog()
    bounds = []
    for pid, transform in zip(graph.part_ids, graph.transforms):
        mesh = Path(resource_root)/'cvx'/(catalog.id_to_stem[pid]+'.cvx.obj')
        vertices, _ = convex_visual_mesh(str(mesh))
        world = vertices @ transform[:3,:3].T + transform[:3,3]
        points = world[:, [0, 2, 1]] * np.array([1, 1, -1]) * LDU_M
        bounds.append((points.min(0), points.max(0)))
    return np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)


def render_graph(graph, resource_root, destination, views=8, *, camera_bounds=None):
    """Deterministic common cameras and registered convex visual geometry."""
    import bricknet
    import pybullet as p
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from .physics_bricknet import collider_geometry, LDU_M
    destination = Path(destination)
    paths = [destination/f'view_{i:02d}.png' for i in range(views)]
    if camera_bounds is None and all(path.is_file() for path in paths):
        return paths
    destination.mkdir(parents=True, exist_ok=True)
    client = p.connect(p.DIRECT)
    try:
        catalog = bricknet.load_catalog()
        palette = color_table(str(resource_root))
        change = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
        all_points = []
        for pid, color, transform in zip(graph.part_ids, graph.colors, graph.transforms):
            collider = Path(resource_root)/'cvx'/(catalog.id_to_stem[pid]+'.cvx.obj')
            vertices, triangles = convex_visual_mesh(str(collider))
            all_points.append((vertices@transform[:3, :3].T+transform[:3, 3])@change.T*LDU_M)
            visual = p.createVisualShape(p.GEOM_MESH, vertices=vertices.tolist(), indices=triangles.flatten().tolist(), meshScale=[LDU_M]*3,
                rgbaColor=palette.get(color, {'rgba': [.55, .55, .55, 1]})['rgba'],
                flags=p.VISUAL_SHAPE_DOUBLE_SIDED, physicsClientId=client)
            if visual < 0:
                raise ValueError('visual mesh creation failed for '+str(collider))
            orientation = change@transform[:3, :3]
            if np.linalg.det(orientation) < 0:
                raise ValueError('Mirrored mesh rendering requires an explicit reflected mesh')
            p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual,
                basePosition=(change@transform[:3, 3]*LDU_M).tolist(),
                baseOrientation=Rotation.from_matrix(orientation).as_quat().tolist(), physicsClientId=client)
        points = np.concatenate(all_points)
        lower, upper = (points.min(0), points.max(0)) if camera_bounds is None else camera_bounds
        center = (lower+upper)/2
        radius = max(float(np.linalg.norm(upper-lower))/2, .005)
        distance = radius/math.sin(math.radians(20))*1.15
        projection = p.computeProjectionMatrixFOV(40, 1, max(.0001, distance-radius*2), distance+radius*4)
        for i, path in enumerate(paths):
            camera = p.computeViewMatrixFromYawPitchRoll(center.tolist(), distance,
                yaw=i*360/views, pitch=-25, roll=0, upAxisIndex=2)
            _, _, pixels, _, _ = p.getCameraImage(256, 256, camera, projection,
                renderer=p.ER_TINY_RENDERER, lightDirection=[-1, -1, 2], lightColor=[1, 1, 1],
                lightAmbientCoeff=.65, lightDiffuseCoeff=.6, lightSpecularCoeff=.15,
                shadow=0, physicsClientId=client)
            Image.fromarray(np.asarray(pixels, dtype=np.uint8)[..., :3]).save(path)
        return paths
    finally:
        p.disconnect(client)


class VisualQuality:
    """SigLIP2-base proxy. It is not a calibrated caption-success probability."""
    def __init__(self, root, device='cuda'):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch, self.device = torch, device
        directory = local_model(root, 'google/siglip2-base-patch16-224')
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).to(device).eval()

    def text_features(self, captions):
        inputs = self.processor(text=captions, padding='max_length', truncation=True,
                                max_length=64, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_text_features(**inputs)
        return self.torch.nn.functional.normalize(features, dim=-1)

    def image_features(self, paths):
        from PIL import Image
        images = [Image.open(path).convert('RGB') for path in paths]
        inputs = self.processor(images=images, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_image_features(**inputs)
        return self.torch.nn.functional.normalize(features, dim=-1)

    def score(self, paths, text_features):
        with self.torch.inference_mode():
            image = self.image_features(paths)
            logits = image@text_features.T*self.model.logit_scale.exp()+self.model.logit_bias
            return self.torch.sigmoid(logits).cpu().numpy()
