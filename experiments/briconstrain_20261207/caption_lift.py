"""Teacher-force existing donor actions at their receiving prefix. This is an offline diagnostic."""
from argparse import ArgumentParser
from pathlib import Path
import json
import torch
from peft import PeftModel
from checked_io import save
from common import decoder,N
from controller import replay
from recipes import mapped
from startup import seed_for


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def score(model,tok,caption,prefix,actions):
    """Batch captioned and empty conditioning and gather only continuation token probabilities."""
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    labels=encode("".join(actions))
    first=encode(actions[0])
    contexts=[encode(text)+encode("\n")+encode(prefix) for text in (caption,"")]
    seqs=[c+labels for c in contexts]
    length=max(map(len,seqs))
    ids=torch.tensor([s+[tok.eos_token_id]*(length-len(s)) for s in seqs],device=model.device)
    mask=torch.tensor([[1]*len(s)+[0]*(length-len(s)) for s in seqs],device=model.device)
    logits=model(ids,attention_mask=mask,use_cache=False).logits
    values=[]
    for i,context in enumerate(contexts):
        x=logits[i,len(context)-1:len(context)-1+len(labels)].float().log_softmax(-1)
        v=x.gather(1,ids[i,len(context):len(context)+len(labels),None]).flatten()
        values.append((v.mean().item(),v[:len(first)].mean().item()))
    return dict(tokens=len(labels),conditional=values[0][0],unconditional=values[1][0],
                lift=values[0][0]-values[1][0],first_conditional=values[0][1])


def run(out):
    root=out.parent
    base=root/"briconstrain_20261207"
    folder=root/"visual_agreement_20261208/selected_ordinary_dev/memory_pilot/sequence"
    model,tok=decoder()
    model=PeftModel.from_pretrained(model,base/"adapters/ordinary/adapter",local_files_only=True).merge_and_unload().eval()
    rows=[]; branches=0
    for path in sorted(folder.glob("*/*.json")):
        r=read(path)
        offers=[z for m in r["menus"] for z in m.get("results",[]) if z["outcome"]=="offered"]
        prefix=""
        for index,event in enumerate(r["trace"]):
            if event.get("donor"):
                branches+=1
                occurrences={(i,tuple(z["actions"]),z["family"]) for i in range(len(event["actions"])) for z in offers
                             if z["actions"]==event["actions"][i:i+len(z["actions"])]}
                assert occurrences
                for i,actions,family in sorted(occurrences):
                    before=prefix+"".join(event["actions"][:i])
                    draft=N.proposals(model,tok,r["caption"],before,seed_for(f"{r['seed']}/{r['caption']}",before),width=4)
                    native=sorted({v["text"] for v in draft if v["complete"]})
                    alternatives=[score(model,tok,r["caption"],before,[act])["conditional"] for act in native]
                    rows.append(dict(case=path.stem,seed=r["seed"],branch=index,committed=event["committed"],
                                     prefix=before,actions=actions,family=family,caption=r["caption"],
                                     native_first_actions=native,best_native=max(alternatives,default=None),
                                     **score(model,tok,r["caption"],before,actions)))
            if event["committed"]:prefix+="".join(event["actions"])
        assert prefix==r["program"]
    prefix=(base/"support_prefix.txt").read_text()
    fixtures=[]
    for record in read(base/"procedure_bank.json")["single"]:
        if record["anchor"]!="brick 1x8" or record["steps"]!=["panel 1x2x2 reinforced | trans light blue"]:continue
        for actions in mapped(record,prefix):
            state,receipts=replay(prefix+"".join(actions))
            scores={}
            for color in ("trans light blue","red"):
                caption=f"The {color} reinforced 1x2x2 panel is supported by the red 1x8 brick."
                scores[color]=score(model,tok,caption,prefix,actions)
            fixtures.append(dict(family=record["family"],offset=record["offset"],actions=actions,
                                 nominal_pass=state is not None,receipts=receipts,scores=scores))
    save(out/"caption_lift.json",dict(branches=branches,donors=rows,panel_fixtures=fixtures))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
