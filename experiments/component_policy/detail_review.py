"""Render LDraw source polygons, including coloured subfiles, without giving the reviewer arm IDs."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
import bricknet
from common import C,load,save
from e2brick_plus.semantic import color_table
ROOT=C.RES/'ldraw'
@lru_cache(maxsize=640)
def mesh(file):
    tris=[];cols=[]
    for line in file.read_bytes().decode('utf-8-sig',errors='replace').splitlines():
        a=line.split()
        if len(a)<2 or a[0] not in ('1','3','4'):continue
        col=int(a[1],0)
        if a[0]=='1':
            ref=' '.join(a[14:]).replace(chr(92),'/').lower();f=next((p for base in ('parts','p') if (p:=ROOT/base/ref).is_file()),None)
            if f is None:raise FileNotFoundError(ref)
            t,c=mesh(f);v=np.array(a[2:14],float)
            tris.extend(t@v[3:].reshape(3,3).T+v[:3]);cols.extend(np.where(c==16,col,c))
        else:
            p=np.array(a[2:],float).reshape(-1,3);tris.append(p[:3]);cols.append(col)
            if len(p)==4:tris.append(p[[0,2,3]]);cols.append(col)
    return np.asarray(tris).reshape(-1,3,3),np.array(cols,int)
def draw(code):
    g=bricknet.parse_ldr(code);tris=[];palette=[];table=color_table(str(C.RES))
    for pid,c,m in zip(g.part_ids,g.colors,g.transforms):
        t,cols=mesh(ROOT/'parts'/(C.CAT.id_to_stem[pid]+'.dat'));tris.extend(t@m[:3,:3].T+m[:3,3])
        cols=np.where(cols==16,c,cols);mapped={k:np.array(table.get(k,{'rgba':[.50,.53,.57,1]})['rgba'][:3]) for k in np.unique(cols)}
        palette.extend(mapped[k] for k in cols)
    pts=np.array(tris);palette=np.array(palette);norm=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1.e-8)
    cell=Image.new('RGB',(320,167),'white')
    for j,angle in enumerate([-.40,2.36]):
        yaw=np.array([np.cos(angle),0,np.sin(angle)]);direction=np.array([-np.sin(angle),-.40,np.cos(angle)]);direction/=np.linalg.norm(direction)
        up=np.cross(yaw,direction);proj=pts@np.stack([yaw,-up,direction]).T
        uv=proj[:,:,:2];lo=uv.min(axis=(0,1));hi=uv.max(axis=(0,1));xy=((uv-(lo+hi)/2)*142/max(1,max(hi-lo))+80).astype(int)
        bright=.65+.32*abs(norm@np.array([.28,-.84,-.45]))
        rgb=(palette*bright[:,None]*255).clip(0,255).astype(int)
        view=Image.new('RGB',(160,160),'white');dr=ImageDraw.Draw(view)
        for ix in np.argsort(proj[:,:,2].mean(1)):dr.polygon([tuple(x) for x in xy[ix]],fill=tuple(rgb[ix]))
        cell.paste(view,(j*160,6))
    return cell
def review(d):
    rev=d/'review';labels=load(rev/'inventory.json');failed={}
    for j,(lab,r) in enumerate(labels.items()):
        if j%15==0:sheet=Image.new('RGB',(960,940),'white')
        im=Image.new('RGB',(320,167),'white');f=rev/(lab+'.ldr')
        if f.exists():
            try:im=draw(f.read_text())
            except (FileNotFoundError,ValueError) as e:failed[lab]=str(e)
        x=(j%3)*320;y=(j%15//3)*188
        sheet.paste(im,(x,y+16));ImageDraw.Draw(sheet).text((x+3,y+3),lab+' '+r['id'],fill='black')
        if j%15==14 or j+1==len(labels):sheet.save(rev/f'detail{1+j//15}.jpg',quality=91)
    save(rev/'detail_errors.json',failed)
if __name__=='__main__':review(Path(sys.argv[1]))
