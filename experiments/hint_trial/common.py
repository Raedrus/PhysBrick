import json
import time

import bricknet
import torch

from memory import BASE,live,Memory
from run_profile import activate

D=BASE/'hint_trial'
N=live.native
C=live.C
load=lambda path:json.loads(path.read_text())

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def decoder():
    activate(C);torch.set_num_threads(1)
    paths=[N.local_model(live.ROOT,n) for n in N.MODELS]
    model=N.AutoModelForCausalLM.from_pretrained(paths[0],local_files_only=True,dtype=torch.bfloat16,device_map={'':0}).eval()
    for path in paths[1:]:
        model=N.PeftModel.from_pretrained(model,path,local_files_only=True).merge_and_unload().eval()
    return model,N.AutoTokenizer.from_pretrained(paths[0],local_files_only=True)

def replay(program,physics=False):
    graph=shift=None;proof=[];lines=program.splitlines(True)
    assert len(lines)%2==1
    for stop in range(1,len(lines)+1,2):
        parsed=bricknet.parse_sample(''.join(lines[:stop]))
        assert not parsed.error
        graph,shift,why=N.geometry(parsed.tree,graph,shift);assert why=='PASS'
        if physics:
            receipt=C.stage_receipt(graph);assert receipt[0]=='PASS';proof.append(receipt)
    return graph,shift,proof
