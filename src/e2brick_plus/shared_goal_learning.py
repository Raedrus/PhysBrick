"""Shared SigLIP goal conditioning and observed-parent visual residual learning."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .multijoint_learning import precheck_context
from .program_learning import ProgramNetwork, ProgramFeatureEncoder, FrozenPartBank, program_predictions

VISUAL_DIM=768


class SharedGoalNetwork(ProgramNetwork):
    def __init__(self, **args):
        super().__init__(**args)
        output=5+VISUAL_DIM
        if self.architecture=='program_transformer':
            self.caption=nn.Linear(2*VISUAL_DIM,args.get('width',128))
            self.head[-1]=nn.Linear(self.head[-1].in_features,output)
        else:
            self.network[0]=nn.Linear(self.network[0].in_features-384+2*VISUAL_DIM,self.network[0].out_features)
            self.network[-1]=nn.Linear(self.network[-1].in_features,output)

    def forward(self,*inputs,configuration=False):
        if configuration:inputs=(*inputs[:-1],precheck_context(inputs[-1]))
        return super().forward(*inputs)


class SharedFeatureEncoder(ProgramFeatureEncoder):
    def encode(self,features):
        values=list(super().encode(features))
        parent=np.asarray(features['observed_parent_image_feature'],np.float32)
        if parent.shape!=(VISUAL_DIM,):raise ValueError('expected observed-parent SigLIP feature')
        if values[6].shape!=(VISUAL_DIM,):raise ValueError('expected SigLIP caption feature')
        values[6]=np.r_[values[6],parent]
        return tuple(values)


def candidate_image_prediction(output,caption_and_parent):
    return F.normalize(caption_and_parent[:,VISUAL_DIM:]+output[:,5:],dim=-1)


class SharedGoalEnsemble:
    def __init__(self,run,architecture,root,device='cpu'):
        from .semantic import color_table
        run=Path(run);self.device=device;self.members=[]
        self.captions=json.loads((run/'caption_vectors.json').read_text())
        palette=color_table(str(Path(root)/'data/resources'))
        for seed in range(3):
            saved=torch.load(run/'checkpoints'/f'{architecture}_seed_{seed}.pt',map_location=device,weights_only=True)
            model=SharedGoalNetwork(**saved['model_args']).to(device);model.load_state_dict(saved['state_dict'])
            bank=FrozenPartBank(saved['encoder_checkpoint'],device)
            encoder=SharedFeatureEncoder(bank,palette,self.captions,cap=saved['model_args']['cap'])
            self.members.append((model.eval(),encoder,saved['normalization']))

    def add_captions(self,captions,vectors):
        self.captions.update({c:np.asarray(v).tolist() for c,v in zip(captions,vectors)})

    def predict(self,features,configuration=False):
        members=[]
        for model,encoder,norm in self.members:
            values=[]
            for start in range(0,len(features),32):
                rows=[encoder.encode(f) for f in features[start:start+32]]
                inputs=[torch.as_tensor(np.stack([r[i] for r in rows]),device=self.device) for i in range(8)]
                with torch.inference_mode():
                    output=model(*inputs,configuration=configuration)
                    value=output[:,4].float().cpu().numpy()*norm['immediate_std']+norm['immediate_mean'] if configuration else program_predictions(output,norm)
                values.append(value)
            members.append(np.concatenate(values))
        prediction=np.mean(members,axis=0)
        return prediction if configuration else (prediction,prediction[:,3]-.15*np.log1p(prediction[:,1]))
