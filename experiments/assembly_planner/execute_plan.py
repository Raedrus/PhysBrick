"""Execute an independently predicted part plan in BrickNet connector coordinates."""
from collections import Counter,defaultdict
from functools import lru_cache
import difflib,re,time
import numpy as np
import bricknet
from bricknet.graph import _part_info
from bricknet.tree import i2id
from e2brick_plus.connector_learning import mating_class,FAMILIES
from e2brick_plus.interface_generation import exposed_ports
from common import BASE,C,N,load
from geometry_ranker import TextEncoder,pose_vector
from procedure_model import D as MEMORY
from run_profile import digest

@lru_cache(maxsize=8192)
def corners(pid):
    pts,_=N.collider_geometry(str(C.RES/'cvx'/(C.CAT.id_to_stem[pid]+'.cvx.obj')))
    return np.array(np.meshgrid(*np.stack([pts.min(0),pts.max(0)],1))).T.reshape(-1,3)
def box(pid,m):
    p=corners(pid)@m[:3,:3].T+m[:3,3]
    return (p.min(0),p.max(0))
def colour_name(s):
    palette=C.CAT.color_to_code
    s=s.strip().replace('gray','grey').replace('translucent','trans').replace('transparent','trans').replace('-',' ')
    if s in palette:return s
    s={'grey':'light bluish grey','brown':'reddish brown','beige':'tan','clear':'trans clear','trans':'trans clear','silver':'metallic silver','gold':'pearl gold','dark grey':'dark bluish grey','light grey':'light bluish grey'}.get(s,s)
    if s in palette:return s
    near=difflib.get_close_matches(s,list(palette),n=1,cutoff=.4)
    return near[0] if near else 'light bluish grey'

@lru_cache(maxsize=150000)
def local_pose(hpid,cpid,command):
    # Calculate the action transform using native BrickNet grammar, including hinge, ball and fixed conventions.
    code=f'a {C.CAT.id_to_name[hpid]} | white\nb {C.CAT.id_to_name[cpid]} | white\na {command}\n'
    tree=bricknet.parse_sample(code)
    if tree.error:return None
    graph=bricknet.tree_to_graph(tree.tree)
    return np.asarray(bricknet.decode_graph(graph)[1])

def native_edges(pc,cc):
    kind=mating_class(pc,cc)
    if kind==5:return
    fam=FAMILIES[kind];pa=i2id(pc[3]);ch=i2id(cc[3])
    if fam=='stud':
        for yaw in (0,90,180,270):yield f'stud {pc[1]} {pa} {cc[1]} {ch} {yaw}'
    elif fam=='axle':
        for flip in ('regular','flip'):
            for slide in (0,10,-10):
                for yaw in (0,90):yield f'axle {pc[1]} {pa} {cc[1]} {ch} {flip} {yaw} {slide}'
    else:
        pre=f'{fam} {i2id(int(pc[1]))} {pc[2]} {pa} {ch}'
        if fam=='fixed':yield pre
        elif fam=='hinge':
            for flip in ('regular','flip'):
                for yaw in (0,90,180,270):yield pre+f' {flip} {yaw}'
        elif fam=='ball':
            for angles in ('0 0 0','90 0 0','0 0 90','0 90 0'):yield pre+' '+angles

class Prior:
    def __init__(self):
        assert digest(MEMORY/'motifs.json')==load(MEMORY/'motif_meta.json')['sha256']
        self.units=load(MEMORY/'motifs.json');self.index=defaultdict(list);self.count=Counter();self.names=set()
        self.weights=np.load(MEMORY/'geometry_weights.npy')
        self.enc=TextEncoder()
        for u in self.units:
            self.index[(u['name'],u['kind'],u['sub'],u['pol'])].append(u)
            self.count[u['name']]+=1;self.names.add(u['name'])
    def substitutes(self,name):
        head=name.split()[0];dims=re.findall(r'\d+x\d+',name)
        def sim(n):
            return .5*difflib.SequenceMatcher(None,n,name).ratio()+.35*bool(dims and dims[0] in n)+.15*min(self.count[n]/10,1)
        names=[n for n in self.names if n!=name and n.split()[0]==head]
        if head in ('technic','plant','minifig','wheel','hinge'):
            names=[n for n in names if n.split()[:2]==name.split()[:2]]
        return sorted(names,key=lambda n:(-sim(n),n))[:2]

def rank_offers(g,pid,col,role,preferred,prior,capemb,layout=None):
    name=C.CAT.id_to_name[pid];ci=_part_info(pid);n=len(g.part_ids)
    previous=[box(p,m) for p,m in zip(g.part_ids,g.transforms)]
    lo=np.min([a for a,b in previous],0);hi=np.max([b for a,b in previous],0);span=np.maximum(hi-lo,20)
    center=(hi+lo)/2;cloud=np.stack([lo,hi]);out={}
    left=bool(re.search(r'\bleft\b',role));right=bool(re.search(r'\bright\b',role))
    front=bool(re.search(r'\b(front|bow|nose)\b',role));rear=bool(re.search(r'\b(rear|back|stern)\b',role))
    side=bool(re.search(r'\b(side|sideways|headlight|eye|frontal|front-facing|horizontal axle)\b',role))
    under=bool(re.search(r'\b(under|underneath|bottom)\b',role))
    lens=bool(prior and col.startswith('trans') and 'round' in name and re.search(r'light|lamp|beacon',role))
    portlist=exposed_ports(g);portlist.sort(key=lambda hp:hp[0]!=preferred)
    ports_used=0;limit=2400
    for host,h in portlist:
        pinfo=_part_info(g.part_ids[host]);pc=pinfo.conns[h];ppid=g.part_ids[host];hw=g.transforms[host]
        templates=prior.index.get((name,pc[0],pc[1],pc[2]),[]) if prior else []
        # Rebind donor orientations to this exact current interface, including nonzero joint angles.
        inherited={}
        for u in templates:
            tokens=u['command'][1:];cmd=' '.join(i2id(pc[3]) if t=='PORT' else t for t in tokens)
            val=.9+.3*(u['host_name']==C.CAT.id_to_name[ppid])
            if cmd not in inherited or val>inherited[cmd][0]:inherited[cmd]=(val,u['source'])
        regular=(cmd for cc in ci.conns for cmd in native_edges(pc,cc))
        for cmd in dict.fromkeys([*inherited,*regular]):
            ports_used+=1
            if ports_used>limit:break
            mat=local_pose(ppid,pid,cmd)
            if mat is None:continue
            m=hw@mat;a,b=box(pid,m)
            if b[1]>1e-4:continue
            pos=(a+b)/2;rel=(pos-center)/span
            vol=max(1,np.prod(np.maximum(b-a,1)))
            overlap=sum(np.prod(np.maximum(0,np.minimum(b,y)-np.maximum(a,x)))/vol for x,y in previous)
            # Position on the chosen host and clearance are available before calling the full checker.
            orientation=(1-abs(m[1,1])) if side else max(0,m[1,1])
            score=1.4*(host==preferred)+.5*orientation-2.4*overlap
            score+=.65*(rel[0]*(right-left)+rel[2]*(front-rear))
            if not left and not right:score-=.23*abs(rel[0])
            if not front and not rear:score-=.23*abs(rel[2])
            score+=.35*(rel[1] if under else -rel[1])
            if layout is not None:
                site,face=layout
                normal={'top':(0,-1,0),'bottom':(0,1,0),'left':(-1,0,0),'right':(1,0,0),'front':(0,0,-1),'rear':(0,0,1)}.get(site)
                ha,hb=previous[host];hc=(ha+hb)/2
                if normal is not None:
                    normal=np.array(normal)
                    target=hc+normal*np.maximum(0,(hb-ha+b-a)/2-4)
                    score-=1.8*float(np.sum(abs(pos-target)/np.maximum((hb-ha+b-a)/2,12)))
                if face in ('upright','forward','sideways'):
                    want={'upright':np.array([0,-1,0]),'forward':np.array([0,0,-1]),'sideways':np.array([-1 if site=='left' else 1,0,0])}[face]
                    score+=1.5*float((-m[:3,1])@want)
                if face=='horizontal':score-=.45*abs(float(m[1,0]))
            src=None
            if cmd in inherited:
                val,src=inherited[cmd];score+=val
            if lens:score+=float(capemb@prior.weights@pose_vector(m,cloud))
            act=f'{i2id(n)} {name} | {col}\n{i2id(host)} {cmd}\n'
            key=tuple(m.round(4).flat)
            if key not in out or score>out[key][0]:
                out[key]=(float(score),act,src)
        if ports_used>=limit:break
    return sorted(out.values(),key=lambda a:(-a[0],a[1])),min(ports_used,limit)

def execute(caption,plan,prior):
    t=time.perf_counter();prefix='';g=shift=None;parents={};events=[];physics=geometry=analytic=0
    capemb=prior.enc.encode([caption])[0] if prior else None
    for j,goal in enumerate(plan):
        if physics>=32 or geometry>=96:break
        pid=goal['pid'];col=colour_name(goal['colour']);name=C.CAT.id_to_name[pid]
        role=goal['role'];preferred=parents.get(goal['parent'],None)
        event=dict(plan_step=j,prefix=prefix,part=name,role=role,candidates=[],accepted=None);events.append(event)
        names=[name]+(prior.substitutes(name) if prior else [])
        for ni,choice in enumerate(names):
            if not prefix:offers=[(0.,f'a {choice} | {col}\n',None)]
            else:
                offers,cost=rank_offers(g,C.CAT.name_to_id[choice],col,role,preferred,prior,capemb);analytic+=cost
            for rank,act,src in offers[:(8 if ni==0 else 3)]:
                if physics>=32 or geometry>=96:break
                tr=bricknet.parse_sample(prefix+act);assert not tr.error
                geometry+=1
                try:end,delta,why=N.geometry(tr.tree,g,shift)
                except (FileNotFoundError,KeyError):end,why=None,'missing_geometry'
                e=dict(action=act,rank=rank,source=src,geometry=why);event['candidates'].append(e)
                if end is None:continue
                physics+=1;receipt=C.stage_receipt(end);e['physics']=receipt
                if receipt[0]!='PASS':continue
                prefix+=act;g=end;shift=delta;parents[j]=len(end.part_ids)-1
                event.update(accepted=act,source=src,route='motif' if src is not None else ('substitute' if ni else 'analytic'));break
            if event['accepted'] or physics>=32 or geometry>=96:break
    return dict(program=prefix,depth=len(parents),checks=physics,geometry_calls=geometry,analytic=analytic,events=events,seconds=time.perf_counter()-t)
