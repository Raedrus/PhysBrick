"""Caption-scored TRAIN procedures at the shared native-first rescue point."""
import re
from itertools import chain
from time import monotonic
from caption_lift import score
from controller import CheckedStep,Offer,check_step
from recipes import mapped
from relations import colors,score_action


def colour_agrees(caption,action):
    name,shade=action.splitlines()[0].split(" ",1)[1].rsplit(" | ",1)
    words=name.split()
    head = words[1] if words[0] in {"technic","minifig","plant"} and len(words)>1 else words[0]
    if head in {"with","part"} or not head.isalpha(): return True
    shades="|".join(map(re.escape,colors()))
    # Explicit colour immediately preceding the part name, with optional size/modifier.
    pattern=rf"\b({shades})\s+(?:(?:\d+x\d+(?:x\d+)?|reinforced|round|sloped|technic|minifig)\s+){{0,2}}{re.escape(head)}(?:s|es)?\b"
    requested=set(re.findall(pattern,caption.lower().replace('gray','grey').replace('-',' ')))
    basic={"green","blue","red","yellow","orange","brown","grey","pink","purple"}
    return not requested or shade in requested or bool(requested & basic & set(shade.split()))


class CheckedMemory:
    def __init__(self,single,linked,timing):
        self.single=single
        self.linked=linked
        self.timing=timing
        self.continuation=None

    def choose(self,decoder,caption,state,ledger,stage,tried):
        start=monotonic()
        try:
            return self._choose(decoder,caption,state,ledger,stage,tried)
        finally:
            ledger.retrieval_seconds+=monotonic()-start

    def _choose(self,decoder,caption,state,ledger,stage,tried):
        if not state.depth or not ledger.available(): return None
        audit=dict(mode="checked_memory",stage=stage,timing=self.timing,prefix=state.text,attempts=[])
        ledger.menus.append(audit)
        linked=self.linked.ranked(caption,state) if self.linked and stage=="primary" and state.depth+2<=ledger.depth_limit else []
        single=self.single.ranked(caption,state)
        seen=set()
        for _,rec in chain(linked[:32],single[:32]):
            for actions in mapped(rec,state.text):
                actions=tuple(actions)
                if actions in seen or actions[0] in tried: continue
                if len(seen)>=4 or not ledger.available(): return None
                seen.add(actions)
                row=dict(family=rec['family'],offset=rec['offset'],actions=actions)
                audit['attempts'].append(row)
                if not all(colour_agrees(caption,a) for a in actions):
                    row['outcome']='colour_conflict';continue
                placed=[line.partition(' ')[2] for line in state.text.splitlines() if '|' in line]
                relation=decoder.relation_for(caption)
                valid=True
                for a in actions:
                    valid &= score_action(relation,a,placed) is not False
                    placed.append(a.splitlines()[0].partition(' ')[2])
                if not valid:row['outcome']='relation_conflict';continue
                lifts=[]
                for n in range(1,len(actions)+1):
                    if not ledger.available():return None
                    lifts.append(score(decoder.model,decoder.tokenizer,caption,state.text,actions[:n])['lift'])
                    ledger.model_calls+=1
                    if lifts[-1]<=0:break
                row['lift']=lifts
                if lifts[-1]<=0:row['outcome']='nonpositive_lift';continue
                current=state
                accepted=[]
                row['checks']=[]
                for action in actions:
                    if not ledger.available():break
                    child,receipt=check_step(current,action,state.rotation,ledger,mechanics=ledger.mechanics)
                    row['checks'].append(receipt)
                    if child is None:break
                    accepted.append(CheckedStep(current,child,receipt));current=child
                if not accepted:row['outcome']='rejected';continue
                row['outcome']='complete' if len(accepted)==len(actions) else 'partial'
                if len(actions)==2:
                    self.continuation=(accepted[1] if len(accepted)==2 else None,rec['family'])
                return Offer((actions[0],),"memory",rec['family']),accepted[0]
        return None
