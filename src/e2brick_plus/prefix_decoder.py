"""Pretrained BrickNet plus a new prefix-program LoRA and batched decoding."""
from pathlib import Path
import time
import torch
from .semantic import local_model


def load_decoder(root, adapter=None, train=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel,LoraConfig,get_peft_model
    from .stage9_io import read
    root=Path(root);cfg=read(root/'experiments/stage11_v1/protocol.json')
    base=local_model(root,cfg['decoder']['base'])
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,
                                             device_map={'':0},attn_implementation='sdpa')
    for repo in cfg['decoder']['merged_adapters']:
        model=PeftModel.from_pretrained(model,local_model(root,repo),local_files_only=True).merge_and_unload()
    if train:
        c=cfg['training']
        model=get_peft_model(model,LoraConfig(r=c['lora_r'],lora_alpha=c['lora_alpha'],target_modules=c['targets'],
                                             lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads();model.config.use_cache=False
        model.train()
    elif adapter:
        model=PeftModel.from_pretrained(model,adapter,local_files_only=True).merge_and_unload().eval()
    else:model.eval()
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
    model.generation_config.pad_token_id=tok.pad_token_id
    return model,tok


def target_logits(model, row):
    """Compute only supervised-token vocabulary logits, avoiding prompt logits."""
    ids=torch.tensor([row['input_ids']],device='cuda')
    core=model.get_base_model() if hasattr(model,'get_base_model') else model
    hidden=core.model(input_ids=ids,use_cache=False).last_hidden_state
    start=row['label_start']
    logits=core.lm_head(hidden[0,start-1:-1]).float()
    return logits,ids[0,start:]


class CompleteProgram:
    """Stop each batch row at END/STOP; retain all model-emitted text for parsing."""
    def __init__(self,tok,prompt_length):self.tok=tok;self.start=prompt_length
    def __call__(self,ids,scores):
        for i,row in enumerate(ids):
            text=self.tok.decode(row[self.start:],skip_special_tokens=True)
            if text.endswith('END\n') or text.endswith('STOP\n'):
                scores[i]=float('-inf');scores[i,self.tok.eos_token_id]=0
        return scores


def generate_programs(model,tok,prompt,cfg,seed):
    from transformers import LogitsProcessorList
    torch.manual_seed(seed)
    p=tok.encode(prompt,add_special_tokens=False)
    if len(p)+cfg['max_new_tokens']>cfg['max_context_tokens']:
        return [],{'status':'CONTEXT_OVERFLOW','prompt_tokens':len(p),'seconds':0.}
    ids=torch.tensor([p]*cfg['samples_per_decision'],device='cuda')
    torch.cuda.synchronize();tick=time.monotonic()
    with torch.inference_mode():
        out=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=cfg['temperature'],top_p=cfg['top_p'],
            max_new_tokens=cfg['max_new_tokens'],logits_processor=LogitsProcessorList([CompleteProgram(tok,len(p))]),
            eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)
    torch.cuda.synchronize()
    values=[]
    for tokens in out[:,len(p):]:
        eos=(tokens==tok.eos_token_id).nonzero()
        if len(eos):tokens=tokens[:int(eos[0])]
        values.append({'text':tok.decode(tokens,skip_special_tokens=True),'tokens':len(tokens),'natural_or_control_EOS':bool(len(eos))})
    return values,{'status':'GENERATED','prompt_tokens':len(p),'seconds':time.monotonic()-tick,'generated_tokens':sum(r['tokens'] for r in values)}
