"""Candidate-specific caption grounding and paired instruction supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from .next_model import DecisionModel

class GroundedDecision(DecisionModel):
    """Keep the prototype readouts and add a directly trained text–edit interaction."""
    def __init__(self, text_width, *, pooled=False, width=128):
        super().__init__(text_width, pooled=pooled, width=width)
        self.caption_keys = nn.Linear(text_width,width,bias=False)
        self.edit_query = nn.Sequential(nn.Linear(8,width),nn.SiLU(),nn.Linear(width,width))
        self.grounding_readout = nn.Linear(width,1,bias=False)

    def forward(self, inputs, *, utility=False, cache=None):
        output=super().forward(inputs,utility=utility,cache=cache)
        if utility:
            return output
        rank,phys=output
        text=inputs['caption'][1].to(self.tokens.device)
        keys=self.caption_keys(F.layer_norm(text,(text.shape[-1],)))
        query=self.edit_query(torch.as_tensor(inputs['operation'],device=text.device))
        if self.pooled:
            context=keys.mean(0)
        else:
            attention=torch.softmax(keys @ query / query.numel()**.5,dim=0)
            context=attention @ keys
        return rank+self.grounding_readout(context*query).squeeze(-1),phys

def instruction_swap_loss(left_scores,right_scores):
    """Both rows use the same candidate order [left attachment, right attachment]."""
    left_gap=left_scores[0]-left_scores[1]
    right_gap=right_scores[0]-right_scores[1]
    return (F.softplus(-4*left_gap)+F.softplus(4*right_gap)+F.softplus(-4*(left_gap-right_gap)))/3
