"""Native geometry for v9, with no access to check outcomes."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from bricknet import load_catalog
from bricknet.core import Part
from bricknet.graph import _edge_matrix, _part_info, _tree_edge_row
from bricknet.tree import parse_edge

from contrastive_transfer_candidates import connection_payload, order_hash
from experience_transfer_geometry import anchor_frame, typed
from next_model_refinement_cases import RESOURCES
from e2brick_plus.connector_learning import mating_class
from e2brick_plus.decisions import graph_from_payload, subgraph
from e2brick_plus.interface_generation import exposed_ports

PREFERRED=('3024','3023','3023b','3022','3020','3710','3794b','4073','3069b','3070b',
           '2431','63864','3005','3004','3003','3002','11477','15573','99206','11203',
           '2420','2420b','3176','3623','32124','3460','3666','26601','27925','85984')


@lru_cache(maxsize=128)
def solids(part):
    path=RESOURCES/'cvx'/(load_catalog().id_to_stem[part]+'.cvx.obj')
    return read_collider(path)


def read_collider(path):
    """Build each convex OBJ object from the file-global vertices its faces use."""
    vertices = []
    objects = []
    declared = []
    used = set()
    with path.open() as mesh:
        for line in mesh:
            fields = line.partition('#')[0].split()
            if not fields:
                continue
            tag, *values = fields
            if tag == 'o':
                if declared or used:
                    objects.append((declared, used))
                declared, used = [], set()
            elif tag == 'v':
                declared.append(len(vertices))
                vertices.append([float(value) for value in values[:3]])
            elif tag == 'f':
                for value in values:
                    index = int(value.split('/', 1)[0])
                    if index == 0 or index < -len(vertices):
                        raise ValueError(f'invalid OBJ vertex index {index} in {path}')
                    used.add(index - 1 if index > 0 else len(vertices) + index)
    if declared or used:
        objects.append((declared, used))
    has_faces = any(used for _, used in objects)
    # Preserve vertex-only colliders and ignore declaration-only objects in faced meshes.
    groups = [sorted(used) if has_faces else declared for declared, used in objects]
    if not groups:
        raise ValueError(f'empty collider {path}')
    if any(group and group[-1] >= len(vertices) for group in groups):
        raise ValueError(f'OBJ face references a missing vertex in {path}')
    points = np.asarray(vertices, dtype=float)
    return tuple(points[group] for group in groups if group)


@lru_cache(maxsize=96)
def hull_data(part):
    result=[]
    for v in solids(part):
        v=np.unique(v,axis=0)
        center=v.mean(0)
        _,singular,basis=np.linalg.svd(v-center,full_matrices=True)
        rank=int(np.sum(singular>1e-8))
        if rank==3:
            hull=ConvexHull(v)
            result.append((hull.equations,v[hull.simplices],None))
        elif rank==2:
            hull=ConvexHull((v-center) @ basis[:2].T)
            outline=v[hull.vertices]
            triangles=np.stack([np.repeat(outline[:1],len(outline)-2,axis=0),
                                outline[1:-1],outline[2:]],axis=1)
            result.append((None,triangles,None))
        elif rank==1:
            u=(v-center) @ basis[0]
            result.append((None,None,(v[u.argmin()],v[u.argmax()])))
        else:
            result.append((None,None,(v[0],v[0])))
    return tuple(result)


def triangle_distance(point, triangles):
    a,b,c=np.moveaxis(triangles,1,0)
    u,v=b-a,c-a
    w=point-a
    normals=np.cross(u,v)
    norm=np.einsum('ij,ij->i',normals,normals)
    projected=w-(np.einsum('ij,ij->i',w,normals)/norm)[:,None]*normals
    uu,vv,uv=(np.einsum('ij,ij->i',x,y) for x,y in ((u,u),(v,v),(u,v)))
    wu,wv=(np.einsum('ij,ij->i',projected,x) for x in (u,v))
    denom=uu*vv-uv*uv
    s,t=(wu*vv-wv*uv)/denom,(wv*uu-wu*uv)/denom
    inside=(s>=-1e-10)&(t>=-1e-10)&(s+t<=1+1e-10)
    minimum=np.min(np.linalg.norm(w[inside]-projected[inside],axis=1),initial=np.inf)
    for x,y in ((a,b),(b,c),(c,a)):
        delta=y-x
        fraction=np.clip(np.einsum('ij,ij->i',point-x,delta)/np.einsum('ij,ij->i',delta,delta),0,1)
        minimum=min(minimum,np.linalg.norm(point-x-delta*fraction[:,None],axis=1).min())
    return float(minimum)


@lru_cache(maxsize=65536)
def local_clearance(part,point):
    q=np.asarray(point)
    minimum=np.inf
    for equations,triangles,segment in hull_data(part):
        if equations is not None and np.all(equations[:,:3]@q + equations[:,3] <= 1e-8):
            return 0.
        if triangles is not None:
            value=triangle_distance(q,triangles)
        else:
            a,b=segment
            d=b-a
            size=float(d@d)
            t=np.clip((q-a)@d/size,0,1) if size>0 else 0.
            value=float(np.linalg.norm(q-a-t*d))
        minimum=min(minimum,value)
    return minimum


def clearance(point,part,pose):
    q=(np.asarray(point)-pose[:3,3]) @ pose[:3,:3]
    return local_clearance(part,tuple(q))


def local_solids(part,pose,frame):
    t=np.linalg.solve(frame,pose)
    return tuple(v@t[:3,:3].T+t[:3,3] for v in solids(part))


def boxes(clouds):
    return np.asarray([np.stack((v.min(0),v.max(0))) for v in clouds])


def depth(box_a,box_b):
    lo=np.maximum(box_a[:,None,0],box_b[None,:,0])
    hi=np.minimum(box_a[:,None,1],box_b[None,:,1])
    return float((hi-lo).min(axis=-1).max())


def native_pose(graph,point,definition):
    payload=connection_payload(graph,point,definition)
    n=len(graph.part_ids)
    pid=graph.part_ids[point[0]]
    line=_tree_edge_row(payload['edge'],point[0],n,pid,definition['part'])
    from bricknet.graph import _EDGE_DT
    structured=np.asarray([line],dtype=_EDGE_DT)[0]
    pose=graph.transforms[point[0]] @ _edge_matrix(structured,pid,definition['part'])
    return payload,pose


def geometry_identity(part,pose,frame):
    points=np.concatenate(local_solids(part,pose,frame))
    cloud=np.unique(np.round(points,4),axis=0)
    return sha256(cloud.tobytes()).hexdigest()


def entry(graph,goal,point,value):
    payload,pose=native_pose(graph,point,value)
    frame=anchor_frame(graph,goal)
    shape=local_solids(value['part'],pose,frame)
    child=_part_info(value['part']).frames[value['port']]
    return dict(part=value['part'],site=point,definition=value,pose=pose,
                box=boxes(shape),child_relative=np.linalg.solve(frame,pose @ child),
                shape=geometry_identity(value['part'],pose,frame),
                params=payload)


def recipe(part,port,yaw,color):
    return dict(part=int(part),port=int(port),family='stud',yaw=int(yaw),color=int(color))


def release_recipe(row,graph,goal):
    later=row['target']
    node=tuple(later['site'])
    assert node==goal
    edge=parse_edge(later['program'].splitlines()[1],[Part(p,c) for p,c in zip(graph.part_ids,graph.colors)],
                    later['part_id'],load_catalog())
    result=recipe(later['part_id'],later['child_port'],edge.yaw,later['color'])
    _,pose=native_pose(graph,goal,result)
    assert np.allclose(pose,later['pose'],atol=1e-4,rtol=0)
    return result


def part_vocabulary(train_counts,spec):
    cat=load_catalog()
    stems={p:i for i,p in enumerate(PREFERRED)}
    # Known early common parts plus a stable sample of compact release TRAIN geometry.
    eligible=[]
    for pid,count in sorted(((int(p),n) for p,n in train_counts.items()),key=lambda x:(-x[1],x[0]))[:1200]:
        stem=cat.id_to_stem[pid]
        f=RESOURCES/'cvx'/(stem+'.cvx.obj')
        if not f.is_file():
            continue
        with f.open() as src:
            header=src.readline()
        dims=np.asarray(list(map(float,header.split()[2:]))).reshape(2,3)
        span=dims[1]-dims[0]
        if not (20<=max(span)<=82 and span[1]<=30):
            continue
        eligible.append((stems.get(stem,100),-count,pid))
    return [pid for _,_,pid in sorted(eligible)[:spec['target_part_limit']]]


def target_choices(base,goal,vocabulary,reference,yaw,color,spec):
    shapes=[]
    parent=_part_info(base.part_ids[goal[0]]).conns[goal[1]]
    reference_type=typed_child(reference['part'],reference['port']) if reference else None
    chosen_types=set()
    if reference:
        shapes.append(entry(base,goal,goal,reference))
    for pid in vocabulary:
        ports=[int(i) for i,c in enumerate(_part_info(pid).conns)
               if mating_class(parent,c)==0 and (reference_type is None or typed_child(pid,i)==reference_type)]
        for port in ports[:spec['target_ports_per_shape']]:
            current=entry(base,goal,goal,recipe(pid,port,yaw,color))
            kind=typed_child(pid,port)
            if reference and not np.allclose(shapes[0]['child_relative'],current['child_relative'],
                                             atol=spec['port_frame_atol'],rtol=0):
                continue
            if (kind,current['shape']) not in chosen_types:
                chosen_types.add((kind,current['shape']))
                shapes.append(current)
    return shapes


def typed_child(part,port):
    return tuple(str(x) for x in _part_info(part).conns[port][:3])


def edits(base,goal,vocabulary,spec,source,cut):
    types=defaultdict(list)
    origin=anchor_frame(base,goal)[:3,3]
    for point in exposed_ports(base):
        if point!=goal:
            types[typed(base,point)].append(point)
    groups=[]
    for kind,points in sorted(types.items()):
        if len(points)<2 or kind[0] not in ('hole','stud'):
            continue
        points=sorted(points,key=lambda s:(round(np.linalg.norm(anchor_frame(base,s)[:3,3]-origin),6),s))[:spec['edit_site_limit']]
        pivot=points[0]
        parent=_part_info(base.part_ids[pivot[0]]).conns[pivot[1]]
        shapes=[]
        for pid in vocabulary:
            for port,c in enumerate(_part_info(pid).conns):
                if mating_class(parent,c)==0:
                    shapes.append((pid,port))
                    break
        for i,(pid,port) in enumerate(shapes[:spec['edits_per_type']]):
            yaw=90*(int(order_hash('edit-yaw',source,cut,i,kind),16)%4)
            g=[]
            for point in points:
                item=entry(base,goal,point,recipe(pid,port,yaw,15))
                item['clearance']=clearance(origin,pid,item['pose'])
                item['origin_distance']=float(np.linalg.norm(item['pose'][:3,3]-origin))
                item['port_distance']=float(np.linalg.norm(anchor_frame(base,point)[:3,3]-origin))
                g.append(item)
            groups.append(g)
    return groups


def admissible_targets(a,b,spec):
    return (a['part']!=b['part'] and a['shape']!=b['shape']
            and typed_child(a['part'],a['definition']['port'])==typed_child(b['part'],b['definition']['port'])
            and np.allclose(a['child_relative'],b['child_relative'],atol=spec['port_frame_atol'],rtol=0))


def pack(value):
    return {k:value[k] for k in ('definition','site','shape')} | {
          'pose':value['pose'].tolist(),'child_mate_frame':value['child_relative'].tolist(),
          **{k:value[k] for k in ('clearance','origin_distance','port_distance') if k in value}}


def canonical(goal,cut,edit_a,edit_b,x,y):
    """Canonical across candidate/target permutation, including equivalent aligned meshes."""
    def pose_entry(v):
        return (v['shape'],tuple(np.round(v['pose'],4).ravel()))
    return order_hash(goal,cut,*sorted(pose_entry(a) for a in (edit_a,edit_b)),
                      *sorted(t['shape'] for t in (x,y)))


def search_slot(base,goal,reference,vocabulary,spec,source,cut,scope):
    yaw=reference['yaw'] if reference else 0
    color=reference['color'] if reference else 15
    targets=target_choices(base,goal,vocabulary,reference,yaw,color,spec)
    if len(targets)<2:
        return [],[],0
    groups=edits(base,goal,vocabulary,spec,source,cut)
    guided,neutral=[],[]
    radial_pairs=0
    tol=spec['geometry_overlap_threshold_ldu']
    for group in groups:
        overlap=np.array([[depth(a['box'],t['box']) for t in targets] for a in group])
        for i,j in combinations(range(len(group)),2):
            a,b=group[i],group[j]
            delta=abs(a['clearance']-b['clearance'])
            if delta>spec['clearance_tolerance_ldu']+1e-8:
                continue
            if a['shape']==b['shape'] or np.allclose(a['pose'],b['pose'],atol=1e-5,rtol=0):
                continue
            radial_pairs+=1
            x_options=[0] if reference else range(len(targets))
            left=np.where((overlap[i]<=tol)&(overlap[j]>tol))[0].tolist()
            right=np.where((overlap[j]<=tol)&(overlap[i]>tol))[0].tolist()
            if reference and scope=='release':
                x=targets[0]
                # Neutral plans use geometric legality and a stable shape tie, without overlap signs.
                options=[k for k in range(1,len(targets)) if admissible_targets(x,targets[k],spec)]
                if options:
                    y=min(options,key=lambda t:order_hash('neutral-target',source,goal,cut,x['part'],targets[t]['shape']))
                    neutral.append((order_hash('neutral-edit',source,goal,cut,a['site'],b['site'],a['part']),
                                    a,b,x,targets[y],delta))
            for first,second in ((left,right),(right,left)):
                ranked_x=[x for x in first if x in x_options]
                ranked_x.sort(key=lambda x:(min(overlap[i,x],overlap[j,x]),-max(overlap[i,x],overlap[j,x]),x))
                for x in ranked_x[:3]:
                    good=[y for y in second if admissible_targets(targets[x],targets[y],spec)]
                    good.sort(key=lambda y:(min(overlap[i,y],overlap[j,y]),-max(overlap[i,y],overlap[j,y]),y))
                    for y in good[:3]:
                        score=(max(min(overlap[i,x],overlap[j,x]),min(overlap[i,y],overlap[j,y])),
                               -min(max(overlap[i,x],overlap[j,x]),max(overlap[i,y],overlap[j,y])),
                               delta,order_hash(source,goal,cut,a['site'],b['site'],targets[x]['shape'],targets[y]['shape']))
                        guided.append((score,a,b,targets[x],targets[y],delta))
    def unique(rows,bound,method):
        outputs=[]
        seen=set()
        keys=set()
        for _,a,b,x,y,delta in sorted(rows,key=lambda r:r[0]):
            key=canonical(goal,cut,a,b,x,y)
            diversity=(a['part'],tuple(sorted((x['part'],y['part']))))
            if key in seen or (method=='shape_guided' and diversity in keys):
                continue
            seen.add(key)
            keys.add(diversity)
            # Model input never receives this search order, shape provenance or raw IDs.
            aa=sorted((a,b),key=lambda z:order_hash('present-edit',source,key,z['shape']))
            tt=sorted((x,y),key=lambda z:order_hash('present-target',source,key,z['shape']))
            outputs.append(dict(id=key,cut=cut,goal=goal,scope=scope,method=method,
                          edits=[pack(z) for z in aa],targets=[pack(z) for z in tt],clearance_delta=delta,
                          release_target_shape=x['shape'] if reference else None))
            if len(outputs)==bound:
                break
        return outputs
    return (unique(guided,spec['release_plans_per_source'],'shape_guided'),
            unique(neutral,spec['neutral_plans_per_source'],'neutral'), radial_pairs)


def source_plan(row,vocabulary,spec,role):
    graph=graph_from_payload(row['fork'])
    goal=tuple(row['target']['site'])
    sid=row['case']['source_id']
    reference=release_recipe(row,graph,goal)
    release,neutral,constructed=[],[],[]
    counts=defaultdict(int)
    for cut in range(spec['max_cut']+1 if role!='challenge_dev' else 0):
        base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
        if goal not in exposed_ports(base) or goal not in exposed_ports(graph) or goal[0]>=len(row['parent']['part_ids']):
            continue
        g,n,radial=search_slot(base,goal,reference,vocabulary,spec,sid,cut,'release')
        counts['release_radial_pairs']+=radial
        release.extend(g)
        neutral.extend(n)
    if role in ('donor_train','fit_train','challenge_dev'):
        options=[p for p in exposed_ports(graph) if p!=goal and p[0]<len(row['parent']['part_ids'])
                 and typed(graph,p)[0]=='stud']
        for other in sorted(options,key=lambda p:order_hash('construct',sid,p))[:spec['train_extra_goal_slots']]:
            # TRAIN-only substitutions keep the actual release prefix and use a distinct public goal slot.
            g,_,radial=search_slot(graph,other,None,vocabulary,spec,sid,0,'constructed_train')
            counts['constructed_radial_pairs']+=radial
            constructed.extend(g[:max(1,spec['constructed_train_plans_per_source']//spec['train_extra_goal_slots'])])
    rows,seen=[],set()
    for g in (*neutral[:spec['neutral_plans_per_source']],*release[:spec['release_plans_per_source']],
              *constructed[:spec['constructed_train_plans_per_source']]):
        if g['id'] not in seen:
            seen.add(g['id'])
            rows.append(g)
    return dict(source=sid,family=row['case']['group_id'],role=role,plans=rows,counts=dict(counts),
                initial_release_reservation=goal)
