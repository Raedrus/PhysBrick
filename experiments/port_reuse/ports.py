"""Observable port geometry of a candidate pair in an installed world frame.

The native LDraw parser enumerates connector mates. No physics or caption grader is
imported. Contact pairing is pairwise in BrickNet's graph._find_pairs; the two-line
queries use the same world poses and numeric serialization as graph_to_ldr.
"""
from functools import lru_cache
import numpy as np
from bricknet import load_catalog,parse_ldr
from bricknet.graph import _part_info

STEMS=load_catalog().id_to_stem
FAMILIES=('stud','hinge','axle','ball','fixed')

def matrix_key(m):
    return tuple(np.asarray(m)[:3].ravel())

@lru_cache(64000)
def line(p,m):
    mat=np.asarray(m).reshape(3,4)
    nums=' '.join(f'{round(v,6)+0.:.12g}' for v in [*mat[:,3],*mat[:,:3].flat])
    return f'1 16 {nums} {STEMS[p]}.dat'

@lru_cache(100000)
def direct(p,a,f,b):
    parsed=parse_ldr(line(p,a)+'\n'+line(f,b))
    # If native alias expansion changes identity, the downstream reconstruction
    # rejects the proposed graph. Never silently index the wrong catalogue frame.
    if parsed.part_ids!=(p,f):return ()
    out=[]
    for e in parsed.edges:
        i,j=int(e['a_conn']),int(e['b_conn'])
        if int(e['a'])==1:i,j=j,i
        out.append((i,j,str(e['family'])))
    return tuple(sorted(out))

def contact_extent(points,scale=20.):
    """Centroid and spread along three axes; independent of contact ordering."""
    if not len(points):return [0.]*6
    return np.tanh(np.r_[np.mean(points,axis=0),np.ptp(points,axis=0)]/scale).tolist()

def saturate(x,n):
    return min(x,n)/n

class Frame:
    def __init__(self,graph):
        self.parts=graph['part_ids'];self.T=np.array(graph['transforms'])
        self.keys=[matrix_key(m) for m in self.T];self.used=set()
        for e in graph['edges']:
            self.used.update(((e['a'],e['a_conn']),(e['b'],e['b_conn'])))
        self.contacts={}

    def from_prefix(self,p,pose):
        k=(p,pose)
        if k not in self.contacts:
            self.contacts[k]=[(n,i,j,kind) for n,(part,pm) in enumerate(zip(self.parts,self.keys))
                              for i,j,kind in direct(part,pm,p,pose)]
        return self.contacts[k]

    def geometry(self,a,trace=False):
        p,f=a['p'],a['f'];sw=np.asarray(a['sw']);fw=np.asarray(a['fw'])
        sk,fk=matrix_key(sw),matrix_key(fw)
        inc=self.from_prefix(p,sk)
        out=direct(p,sk,f,fk)
        extra=self.from_prefix(f,fk)
        host,port=a['n'],a['h']
        info,child=_part_info(p),_part_info(f)
        anchors=[e for e in inc if e[0]==host and e[1]==port]
        used_support={e[2] for e in inc}
        shared_prefix=len({(e[0],e[1]) for e in inc}&{(e[0],e[1]) for e in extra})
        x=[bool(inc),bool(out),bool(anchors),saturate(len(inc),8),saturate(len(out),8),
           saturate(len(extra),8),saturate(shared_prefix,4),saturate(len({e[0] for e in inc}),4),
           saturate(sum(e[0] in used_support for e in out),4),
           saturate(sum((n,i) in self.used for n,i,j,k in inc),4),
           saturate(sum((n,i) in self.used for n,i,j,k in extra),4)]
        s_inc=[e[2] for e in inc];s_out=[e[0] for e in out];f_out=[e[1] for e in out]
        si=info.frames[s_inc];so=info.frames[s_out];fo=child.frames[f_out]
        world_fo=fw@fo
        for frames in (si,so,fo):
            x.extend(contact_extent(frames[:,:3,3]))
        for axes in (so[:,:3,1],fo[:,:3,1],world_fo[:,:3,1]):
            if len(axes):
                x.extend(np.mean(axes,axis=0));x.extend([np.min(np.abs(axes[:,1])),np.max(np.abs(axes[:,1]))])
            else:x.extend([0.]*5)
        for kind in FAMILIES:
            x.extend((min(sum(e[-1]==kind for e in inc),4)/4,min(sum(e[-1]==kind for e in out),4)/4))
        pivot=self.T[host]@_part_info(self.parts[host]).frames[port]
        # Lever vectors measured in the support frame and gravity-aligned world frame.
        contact=world_fo[:,:3,3].mean(axis=0) if len(out) else fw[:3,3]
        pivot_delta=contact-pivot[:3,3]
        offset=fw[:3,3]-contact
        for v in (sw[:3,:3].T@pivot_delta,pivot_delta,offset,(fw[:3,3]-self.T[host,:3,3])):
            x.extend(np.tanh(v/20))
        x.extend(sw[:3,:3].T@fw[:3,1]);x.extend(fw[:3,1]);x.extend(pivot[:3,1])
        if trace:
            return dict(nominated_prefix_port=[host,port],support_pose=sk,feature_pose=fk,
                        anchor_engaged=bool(anchors),formed_prefix_support=inc,formed_support_feature=out,
                        formed_prefix_feature=extra,observed_world_feature_ports=[
                            dict(support_port=h,feature_port=j,family=k,world_position=mat[:3,3].tolist(),
                                 world_axis=mat[:3,1].tolist(),support_axis=(sw[:3,:3].T@mat[:3,1]).tolist())
                            for (h,j,k),mat in zip(out,world_fo)],
                        support_part=p,feature_part=f,context_source=a['donor'],adaptation=a['mode'])
        return np.asarray(x,dtype=np.float32)
