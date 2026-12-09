"""Common visual proxy and cached image features with explicit online/setup costs."""
from pathlib import Path
import time
import numpy as np

from .dataset import graph_fingerprint
from .semantic import VisualQuality,render_graph


class SharedOnlineVisual:
    def __init__(self,root,run,captions):
        self.root,self.run=Path(root),Path(run);tick=time.monotonic()
        self.model=VisualQuality(root);values=self.model.text_features([r['caption'] for r in captions])
        self.text={r['source_id']:v[None] for r,v in zip(captions,values)}
        self.caption_vectors={r['caption']:v.detach().cpu().numpy() for r,v in zip(captions,values)}
        self.cache,self.calls,self.render_costs,self.images={},{},{},{}
        self.calls=[];self.initialization_seconds=time.monotonic()-tick

    def score(self,graph,source_id,phase):
        import torch
        digest=graph_fingerprint(graph);key=(digest,source_id)
        if key in self.cache:
            value=self.cache[key];self.calls.append({'phase':phase,'cache_hit':True,'render_seconds':0.,'visual_inference_seconds':0.,'cold_equivalent_seconds':value['cold_equivalent_seconds']});return value
        tick=time.monotonic();paths=render_graph(graph,self.root/'data/resources',self.run/'renders'/digest,views=8)
        render=time.monotonic()-tick;cold_render=self.render_costs.setdefault(digest,render)
        torch.cuda.synchronize();tick=time.monotonic()
        with torch.inference_mode():
            images=self.model.image_features(paths)
            probabilities=torch.sigmoid(images@self.text[source_id].T*self.model.model.logit_scale.exp()+self.model.model.logit_bias).ravel().cpu().numpy()
            mean=torch.nn.functional.normalize(images.mean(0),dim=-1).float().cpu().numpy()
        torch.cuda.synchronize();inference=time.monotonic()-tick
        p=np.clip(float(probabilities.max()),1e-6,1-1e-6)
        value={'graph_sha256':digest,'visual_max':float(probabilities.max()),'visual_mean':float(probabilities.mean()),'visual_logit':float(np.log(p/(1-p))),
            'view_scores':probabilities.tolist(),'render_seconds':render,'visual_inference_seconds':inference,'cold_equivalent_seconds':cold_render+inference}
        self.cache[key]=value;self.images[digest]=mean
        self.calls.append({'phase':phase,'cache_hit':False,'render_seconds':render,'visual_inference_seconds':inference,'cold_equivalent_seconds':cold_render+inference})
        return value

    def usage(self,start):
        calls=self.calls[start:]
        return {'visual_calls':len(calls),'visual_cache_hits':sum(r['cache_hit'] for r in calls),**{k:sum(r[k] for r in calls) for k in ('render_seconds','visual_inference_seconds','cold_equivalent_seconds')}}

    def save_features(self):
        keys=sorted(self.images)
        np.savez_compressed(self.run/'IMAGE_FEATURES.npz',graph_sha256=np.asarray(keys),image=np.asarray([self.images[k] for k in keys],np.float32))
        return {c:v.tolist() for c,v in self.caption_vectors.items()}
