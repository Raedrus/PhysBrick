"""First-stage scorer. Inputs are caption text, installed part/colour IDs and offered feature types."""
import re
import numpy as np
from torch import nn
from model import CAT,describe,name

STOP=set('with without part type and or on in connector groove round underside top solid stud hollow studs side pin hole w x with brick lego assembly for of the a or vertical horizontal'.split())
# Normalized common catalogue and ordinary language spellings, shared across queries.
SYN=[('windscreen','windshield','canopy'),('tyre','tire','wheel'),('seat','chair'),('mug','cup','drinkware'),('foliage','leaf','leaves','frond'),
     ('steering wheel','steering'),('flower','blossom','bloom','petal'),('propeller','rotor'),('handlebar','handlebars'),('roof','rooftop'),
     ('lampshade','shade'),('gemstone','crystal','gem'),('light','headlight','headlamp','lamp'),('mast','antenna','aerial'),
     ('eye','eyes'),('tabletop','table top','table surface'),('tile','tiled'),('clock','dial'),('spire','finial')]
TONES=set('black white red yellow blue green purple brown tan grey pink orange lavender azure silver gold lime magenta clear transparent translucent'.split())
TRANSP={'clear','transparent','translucent','trans'}
def words(s):
    s=s.lower().replace('gray','grey').replace('tires','tyres').replace('tires','tyres').replace('bluish','').replace('reddish-brown','reddish brown')
    return [w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith(('ss','us')) else w for w in re.findall(r'[a-z]+|\d+x\d+',s)]
def pieces(cap):
    return list(dict.fromkeys([cap]+[x.strip() for x in re.split(r'[.!?;,\n]|\b(?:featuring|including|contrasted with)\b',cap) if len(x.strip())>=4]))
def labels(p,aliases):
    return ' '.join([CAT.id_to_name[p],*aliases.get(str(p),[])])
def vocab(keys,aliases):
    rows=[]
    for p,c in keys:
        n=CAT.id_to_name[p];lab=labels(p,aliases);stems=set(words(lab))-STOP
        for syn in SYN:
            if any(re.search(r'\b'+re.escape(x)+r's?\b',lab) for x in syn):stems.update(w for x in syn for w in words(x))
        colour=CAT.code_to_color.get(c,'');cw=set(words(colour))
        base=cw&TONES
        if 'lime' in base:base.add('green')
        if 'azure' in base:base.add('blue')
        if 'lavender' in base:base.add('purple')
        if cw&TRANSP:base|=TRANSP
        rows.append((stems,base,cw,n,colour))
    return rows
def texts(captions,keys,aliases):
    s=set()
    for cap in captions:s.update(pieces(cap))
    for p,c in keys:s.update((describe(p,c),name(p,aliases)))
    return s
def vectors(cap,prefix,keys,rows,emb,aliases):
    ss=pieces(cap);tokens=words(cap);locations={}
    for j,w in enumerate(tokens):locations.setdefault(w,[]).append(j)
    phrases=np.stack([emb[t] for t in ss])
    feat=np.stack([emb[describe(p,c)] for p,c in keys]);names=np.stack([emb[name(p,aliases)] for p,c in keys])
    cos=phrases@feat.T;sem=phrases@names.T
    present=set(prefix);pids={p for p,c in prefix};cols={c for p,c in prefix}
    colors_at=[j for j,t in enumerate(tokens) if t in TONES]
    px=np.mean([emb[describe(p,c)] for p,c in prefix],axis=0)
    out=[]
    for i,((p,c),(stems,base,cw,n,colour)) in enumerate(zip(keys,rows)):
        mentions=[j for w in stems for j in locations.get(w,[])]
        hits=[j for w in base for j in locations.get(w,[])]
        # Give short adjective-noun bindings more weight than a colour elsewhere in the caption.
        before=min([j-k for j in mentions for k in hits if k<j] or [100])
        after=min([k-j for j in mentions for k in hits if k>=j] or [100])
        dist=min(before,after);nearest=min([abs(j-k) for j in mentions for k in colors_at] or [100])
        modifiers=cw&{'light','dark','medium','bright','trans'}
        correct_modifier=any(k>0 and tokens[k-1] in modifiers for k in hits)
        trans=bool(cw&TRANSP)
        clash=any(k>0 and tokens[k-1] in TRANSP for k in hits) and not trans
        out.append([cos[0,i],sem[0,i],cos[:,i].max(),sem[:,i].max(),float(px@feat[i]),float(px@names[i]),
                    bool(mentions),min(3,len(set(tokens)&stems))/3,bool(hits),np.exp(-before/3),np.exp(-after/3),
                    dist<=nearest and dist<=3,nearest<=3 and dist>nearest,correct_modifier,clash,
                    trans and bool(set(tokens)&TRANSP),p in pids,c in cols,(p,c) in present,
                    len(mentions)>1,colour in cap.lower() if colour else False])
    return np.array(out,dtype=np.float32)
def network(d):return nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,12),nn.ReLU(),nn.Linear(12,1))
