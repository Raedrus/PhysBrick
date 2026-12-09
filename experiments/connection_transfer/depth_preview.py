"""Orthographic LDraw previews with per-pixel depth and catalogue alpha."""
from functools import lru_cache
import bricknet
import numpy as np
from PIL import Image
from common import C
from detail_review import mesh,ROOT
from e2brick_plus.semantic import color_table

@lru_cache(maxsize=1)
def palette():
    return color_table(str(C.RES))


def raster(triangle, width):
    lower=np.maximum(np.ceil(triangle[:,:2].min(0)-.5),0).astype(int)
    upper=np.minimum(np.floor(triangle[:,:2].max(0)-.5),width-1).astype(int)
    if (lower>upper).any():
        return None
    a,b,c=triangle
    u=b-a;v=c-a
    determinant=u[0]*v[1]-u[1]*v[0]
    if abs(determinant)<1.e-9:
        return None
    xmin,ymin=lower;xmax,ymax=upper
    ys,xs=np.ogrid[ymin:ymax+1,xmin:xmax+1]
    x=xs+.5-a[0];y=ys+.5-a[1]
    s=(x*v[1]-y*v[0])/determinant
    t=(u[0]*y-u[1]*x)/determinant
    inside=(s>=-1.e-9)&(t>=-1.e-9)&(s+t<=1.+1.e-9)
    return np.s_[ymin:ymax+1,xmin:xmax+1],inside,a[2]+s*u[2]+t*v[2]


def triangles(graph):
    points=[];colours=[];owners=[]
    table=palette();default={'rgba':[.50,.53,.57,1.]}
    for owner,(pid,col,transform) in enumerate(zip(graph.part_ids,graph.colors,graph.transforms)):
        geometry,local=mesh(ROOT/'parts'/(C.CAT.id_to_stem[pid]+'.dat'))
        assigned=np.where(local==16,col,local)
        points.extend(geometry@transform[:3,:3].T+transform[:3,3])
        colours.extend(table.get(code,default)['rgba'] for code in assigned)
        owners.extend([owner]*len(local))
    points=np.asarray(points);colours=np.asarray(colours)
    normals=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1.e-8)
    colours[:,:3]*=(.65+.32*abs(normals@np.array([.28,-.84,-.45])))[:,None]
    return points,colours,np.asarray(owners)


def render_view(data,angle,width=320):
    points,colours,owners=data
    right=np.array([np.cos(angle),0,np.sin(angle)])
    to_camera=np.array([-np.sin(angle),-.4,np.cos(angle)])
    to_camera/=np.linalg.norm(to_camera)
    camera=points@np.stack([right,-np.cross(right,to_camera),to_camera]).T
    projected=camera[:,:,:2];lo=projected.min(axis=(0,1));hi=projected.max(axis=(0,1))
    camera[:,:,:2]=(projected-(lo+hi)/2)*(.89*width)/max(1,max(hi-lo))+width/2
    shape=(width,width)
    opaque_depth=np.full(shape,-np.inf);opaque_idx=np.full(shape,-1,dtype=int)
    # Each translucent part contributes its frontmost surface at the pixel. Using
    # a separate material layer for each part prevents double tinting on its inner faces.
    transparent={}
    for ix,tri in enumerate(camera):
        result=raster(tri,width)
        if result is None:continue
        bounds,mask,z=result
        if colours[ix,3]>=1.:
            depth,index=opaque_depth,opaque_idx
        else:
            owner=owners[ix]
            if owner not in transparent:
                transparent[owner]=(np.full(shape,-np.inf),np.full(shape,-1,dtype=int))
            depth,index=transparent[owner]
        visible=mask&(z>depth[bounds]+1.e-8)
        depth[bounds][visible]=z[visible];index[bounds][visible]=ix
    rgb=np.ones((*shape,3))
    occupied=opaque_idx>=0
    rgb[occupied]=colours[opaque_idx[occupied],:3]
    if transparent:
        depth=np.stack([layer[0] for layer in transparent.values()])
        index=np.stack([layer[1] for layer in transparent.values()])
        order=np.argsort(depth,axis=0)
        sorted_depth=np.take_along_axis(depth,order,axis=0)
        sorted_index=np.take_along_axis(index,order,axis=0)
        for z,idx in zip(sorted_depth,sorted_index):
            visible=(idx>=0)&(z>opaque_depth+1.e-8)
            rgba=colours[idx[visible]]
            rgb[visible]=rgba[:,:3]*rgba[:,3:]+rgb[visible]*(1-rgba[:,3:])
    return Image.fromarray((np.clip(rgb,0,1)*255).round().astype('uint8'))


def draw(code,pixels=160):
    data=triangles(bricknet.parse_ldr(code))
    result=Image.new('RGB',(pixels*2,pixels+7),'white')
    for j,angle in enumerate((-.4,2.36)):
        view=render_view(data,angle,max(320,pixels)).resize((pixels,pixels),Image.Resampling.LANCZOS)
        result.paste(view,(j*pixels,4))
    return result
