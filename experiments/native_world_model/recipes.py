"""Extract contiguous native programs and rebind their primary anchor to matching installed moulds."""
import re
from bricknet.tree import i2id,id2i
from world_protocol import OUT,read,write,SEEDS,digest


def words(caption):
    return set(re.findall(r"[a-z]{3,}",caption.lower()))-set("this lego model represents features with from that and the".split())


def similarity(one,two):
    a,b=words(one),words(two)
    return len(a&b)/max(1,len(a|b))


def name(line):
    return line.partition(" ")[2].split(" | ")[0]


def extract(q):
    result={}
    for seed in ((0,) if q["split"]=="donor" else SEEDS):
        t=read(OUT/"original"/q["id"]/str(seed)/"trace.json")
        accepted=[item["text"] for event in t["events"] for item in event["decisions"] if item.get("status")=="accepted"]
        for i,action in enumerate(accepted):
            for length in (1,2,3):
                actions=accepted[i:i+length]
                if len(actions)!=length:
                    continue
                parents=[]
                for act in actions:
                    lines=act.strip().splitlines()
                    parents.append(id2i(lines[1].split()[0]) if len(lines)==2 else -1)
                if any(p<i for p in parents[1:]):
                    continue
                anchor=parents[0]
                rec=dict(anchor=name(accepted[anchor].splitlines()[0]) if anchor>=0 else None,
                         steps=[a.splitlines()[0].partition(" ")[2] for a in actions],
                         commands=[a.splitlines()[1].partition(" ")[2] if len(a.splitlines())==2 else "" for a in actions],
                         parents=[-1]+[p-i for p in parents[1:]],caption=q["caption"],source=q["id"],
                         seed=seed,offset=i)
                result.setdefault(str((rec["anchor"],rec["steps"],rec["commands"],rec["parents"])),rec)
    return list(result.values())


def mapped(recipe,prefix):
    parts=[name(line) for line in prefix.splitlines() if "|" in line]
    roots=[i for i,p in enumerate(parts) if p==recipe["anchor"]] if parts else ([-1] if recipe["anchor"] is None else [])
    for host in roots:
        seq=[]
        for j,(piece,cmd,par) in enumerate(zip(recipe["steps"],recipe["commands"],recipe["parents"])):
            step=f"{i2id(len(parts)+j)} {piece}\n"
            if cmd:
                step+=f"{i2id(host if par<0 else len(parts)+par)} {cmd}\n"
            seq.append(step)
        yield seq


def bank():
    cases=read(OUT/"cohort.json")
    sources={q["id"]:extract(q) for q in cases if q["split"] in ("fit","donor")}
    write(OUT/"recipes.json",sources)
    pairs={}
    for q in cases:
        if q["split"]!="fresh":
            continue
        donors=[p for p in cases if p["split"]=="donor"]
        def score(p):
            return similarity(q["caption"],p["caption"]),p["id"]
        rel=max((p for p in donors if p["domain"]==q["domain"]),key=score)
        un=min((p for p in donors if p["domain"]!=q["domain"]),key=score)
        count=min(len(sources[rel["id"]]),len(sources[un["id"]]))
        pairs[q["id"]]=dict(related=rel["id"],unrelated=un["id"],count=count)
    write(OUT/"addition_pairs.json",pairs)
