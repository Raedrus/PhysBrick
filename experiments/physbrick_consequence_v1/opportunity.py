"""Audit archived caption slates and checked TRAIN motif recurrence."""

from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
import re
from time import monotonic

from bricknet.graph import _part_info
from bricknet.tree import i2id
import numpy as np

from attachments import pose_command
from controller import Ledger, check_step, replay
from controlled import CAT, GOALS, IDENTITY, digest, geometry_status, public_case
from port_binding import binding_signature
from procedure_model import part, steps
from stage11_enroll import Registry, conflict
from week2 import fingerprint, read
from checked_io import save

from run import OUT, RESERVE, SCRIPTS, inventory, library, protected_families, read_rows, save_rows, verify_registration


MIXED = "dpop_mixed_mid"
WIDE = "physbrick_w4"
NARROW = "physbrick_w4r2"
WHEEL = re.compile(r"\b(?:wheel|tire|tyre|rim)\b")
FRACTIONS = ("narrow", "wide_only", "neither", "unassessable")
PART_CLASSES = ("axle","ball","bar","beam","bracket","clip","cone","cylinder","dish","hinge","panel",
                "pin","plate","slope","tile","turntable","wedge","wheel")


def literal_pattern(words):
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(word) for word in sorted(words, key=lambda s:(-len(s),s)))
                      + r")(?![a-z0-9])")


def normalize(text):
    return " ".join(re.sub(r"\b(translucent|transparent)\s+", "trans ",
                           text.lower().replace("gray","grey").replace("-"," ")).split())


class CueMatcher:
    def __init__(self):
        self.literal_parts = {normalize(name): name for name in CAT.id_to_name if len(name.split())>1}
        self.literals = literal_pattern(self.literal_parts | dict.fromkeys(PART_CLASSES))
        self.colours = {normalize(name):name for name in CAT.color_to_code}
        self.colour_pattern = literal_pattern(self.colours)
        self.uncertain = re.compile(r"\b(no|without|maybe|might|possibly|or|appears|looks like|seems|like a|like an)\b")

    def parse(self, caption):
        cues, ambiguous = set(), 0
        for raw in re.split(r"[.!?;\n]", caption):
            text = normalize(raw)
            names = list(self.literals.finditer(text))
            colours = list(self.colour_pattern.finditer(text))
            if self.uncertain.search(text) or re.search(r"\b(?:tone|color|colour|colored|coloured)\b", text) and len(colours)>1:
                ambiguous += bool(names or colours)
                continue
            paired = set()
            for name in names:
                known = self.literal_parts.get(name[0], name[0])
                matches = [i for i, color in enumerate(colours) if 0 <= name.start()-color.end() <= 3
                           and not text[color.end():name.start()].strip()]
                if len(matches)==1 and not re.search(r"\band\s*$", text[:colours[matches[0]].start()]):
                    k = matches[0]
                    cues.add((known,self.colours[colours[k][0]]))
                    paired.add(k)
                else:
                    cues.add((known,""))
            for k,c in enumerate(colours):
                if k not in paired:
                    cues.add(("",self.colours[c[0]]))
        return sorted(cues), ambiguous

    @staticmethod
    def matches(cue, declaration):
        mould, colour = declaration
        name, paint = cue
        part_match = not name or name == mould or (name in PART_CLASSES and re.search(
            r"\b"+re.escape(name)+r"\b", mould))
        return bool(part_match and (not paint or paint == colour))

    def specification(self):
        return dict(parts_sha256=digest(self.literal_parts), colours_sha256=digest(self.colours),
                    part_classes=PART_CLASSES, exclusions=self.uncertain.pattern,
                    pairing="adjacent unambiguous part and colour; otherwise literal single cue",
                    spelling="lowercase, grey aliases, normalized trans and hyphen",
                    ambiguity="exclude uncertain, negative and disjunctive clauses")


def archived_rows(width):
    folder = RESERVE / width
    result = {}
    artifacts = {}
    for view in read(folder / "visual/endpoints.json"):
        if view["arm"] != MIXED:
            continue
        path = Path(view["endpoint"])
        assert path.resolve().is_relative_to(folder.resolve())
        assert fingerprint(path) == view["endpoint_sha256"]
        row = read(path)
        assert (view["family"],view["seed"],view["caption"]) == (row["family"],row["seed"],row["caption"])
        result[row["family"],row["seed"]] = row
        artifacts[str(path)] = view["endpoint_sha256"]
    assert len(result)==120
    return result,artifacts


def frames_and_actions(row):
    prefix, frame = "", IDENTITY
    poses, actions = {"": IDENTITY}, {}
    origins = {}
    for event in row["trace"]:
        if not event["committed"]:
            continue
        moves = event["actions"]
        if event["source"] == "rotated_start":
            assert len(moves)==2 and prefix==moves[0] and "rotation" in event
            actions[prefix] = moves[1]
            origins[prefix] = event["source"]
            prefix = "".join(moves)
            frame = event["rotation"]
            poses[prefix] = frame
            continue
        sources = event["source"].split("+")
        for i, move in enumerate(moves):
            actions[prefix]=move
            origins[prefix]=sources[i] if i<len(sources) else event["source"]
            prefix+=move
            poses[prefix]=frame
    assert prefix==row["program"]
    batches=defaultdict(list)
    for menu in row["menus"]:
        if menu["mode"]=="proposal_batch":
            batches[menu["prefix"]].extend(menu["draws"])
    return poses,actions,origins,batches


def cue_audit(out):
    matcher=CueMatcher()
    save(out/"cue_matcher.json",matcher.specification())
    narrow,n_files=archived_rows(NARROW)
    wide,w_files=archived_rows(WIDE)
    protected,_=protected_families()
    assert narrow.keys()==wide.keys() and not ({g for g,_ in narrow} & protected)
    runs, probes = [], []
    for (family,seed), n in sorted(narrow.items()):
        w=wide[family,seed]
        n_pose,n_act,n_source,n_batch=frames_and_actions(n)
        w_pose,w_act,_,w_batch=frames_and_actions(w)
        cues,ambiguity=matcher.parse(n["caption"])
        seen={}
        for prefix,frame in n_pose.items():
            if (len(steps(prefix))>=2 and prefix in w_pose and prefix in n_batch and prefix in w_batch
                    and np.allclose(frame,w_pose[prefix],atol=1e-9,rtol=0) and n_act.get(prefix)!=w_act.get(prefix)):
                seen[prefix]=["first_common_disagreement"]
                break
        if n["stop"]=="candidate_pool_exhausted" and n["depth"]>=2 and n["program"] in n_batch:
            seen.setdefault(n["program"],[]).append("terminal_exhaustion")
        summary=dict(family_id=family,seed=seed,caption_cues=cues,ambiguous_clauses=ambiguity,
                     narrow_stop=n["stop"],wide_stop=w["stop"],narrow_depth=n["depth"],wide_depth=w["depth"],
                     states=[], reason=None)
        if not seen or not cues:
            summary["reason"]="no_supported_cue" if not cues else "no_eligible_common_state_or_terminal"
        for prefix, strata in seen.items():
            remaining=[cue for cue in cues if not any(matcher.matches(cue,part(move)) for move in steps(prefix))]
            frame=n_pose[prefix]
            assessed=dict(prefix_hash=digest(prefix),frame_hash=digest(frame),strata=strata,
                          remaining=remaining,classification="unassessable",reason=None,shift_eligible=False)
            summary["states"].append(assessed)
            if not remaining or prefix not in w_pose or not np.allclose(frame,w_pose[prefix],rtol=0,atol=1e-9) or prefix not in w_batch:
                assessed["reason"]="no_missing_cue" if not remaining else "no_matched_wide_frame_and_slate"
                continue
            state,receipts=replay(prefix,np.asarray(frame),mechanics=True)
            if state is None:
                assessed["reason"]="prefix_not_independently_verified"
                probes.append(dict(family_id=family,seed=seed,prefix=prefix,frame=frame,prefix_replay=receipts))
                continue
            slates={label:list(dict.fromkeys(d["text"] for d in batch[prefix]
                     if d.get("complete") and not d.get("eos") and d.get("text"))) for label,batch in (("narrow",n_batch),("wide",w_batch))}
            attempts,pass_moves,unknown=[],set(),False
            ledger=Ledger(float("inf"),placement_limit=1000,check_limit=1000,geometry_limit=1000)
            for action in dict.fromkeys(slates["narrow"]+slates["wide"]):
                matches=[cue for cue in remaining if matcher.matches(cue,part(action))]
                result,receipt=check_step(state,action,np.asarray(frame),ledger,mechanics=True)
                status=receipt.get("load",{}).get("status",geometry_status(receipt["geometry"]))
                if matches and result:
                    pass_moves.add(action)
                unknown|=bool(matches and status=="UNKNOWN")
                attempts.append(dict(action=action, status=status, cues=matches, receipt=receipt,
                                     narrow=action in slates["narrow"],wide=action in slates["wide"]))
            narrow_hits=pass_moves&set(slates["narrow"])
            wide_hits=pass_moves&set(slates["wide"])
            if narrow_hits:
                assessed["classification"]="narrow"
            elif wide_hits:
                assessed["classification"]="wide_only"
            elif not unknown:
                assessed["classification"]="neither"
            else:
                assessed["reason"]="cue_action_unresolved"
            chosen=n_act.get(prefix)
            assessed["shift_eligible"]=bool(chosen and n_source[prefix]=="native" and
                not any(matcher.matches(cue,part(chosen)) for cue in remaining) and narrow_hits)
            probes.append(dict(family_id=family,seed=seed,prefix=prefix,frame=frame,prefix_replay=receipts,attempts=attempts,
                          stock_continuation=chosen, stock_source=n_source.get(prefix),
                          online_candidate_replay=dict(geometry=ledger.geometry_calls,mechanics=ledger.checks)))
        runs.append(summary)
    save_rows(out/"caption_audit_runs.jsonl",runs)
    save_rows(out/"caption_audit_receipts.jsonl",probes)
    states=[(row["family_id"],s) for row in runs for s in row["states"]]
    assessed_families={family for family,s in states if s["classification"]!="unassessable"}
    return dict(runs=len(runs),families=len({r["family_id"] for r in runs}),states=len(states),
                state_counts=Counter(s["classification"] for _,s in states),
                family_counts={k: len({f for f,s in states if s["classification"]==k}) for k in FRACTIONS[:3]}
                               | {"unassessable":len({r["family_id"] for r in runs}-assessed_families)},
                shift_eligible_families=len({f for f,s in states if s["shift_eligible"]}),
                eligible_family_overlap_with_controlled=len(({f for f,_ in narrow}) &
                    {r["family_id"] for s in ("train","val") for r in read_rows(out/f"{s}_public.jsonl")}),
                ambiguous_runs=sum(bool(r["ambiguous_clauses"]) for r in runs),
                no_state_or_cue=Counter(r["reason"] for r in runs if r["reason"]),
                stop_narrow=Counter(r["narrow_stop"] for r in runs),stop_wide=Counter(r["wide_stop"] for r in runs),
                exact_replay_attempts=sum(len(r.get("attempts",[])) for r in probes),
                archived_sha256=n_files|w_files)


def connected_subsets(family, graph, cap=500):
    neighbours=defaultdict(set)
    for edge in graph.edges:
        a,b=int(edge["a"]),int(edge["b"])
        neighbours[a].add(b)
        neighbours[b].add(a)
    level={frozenset((i,)) for i in range(len(graph.part_ids))}
    for size in range(2,6):
        expanded={group|{j} for group in level for i in group for j in neighbours[i]-group}
        ranked=sorted(expanded,key=lambda group:digest([family,size,sorted(group)]))
        level=set(ranked[:cap])
        if size>=3:
            yield size, ranked[:cap], len(ranked)>cap


def edge_record(g,edge):
    a,b,ap,bp=[int(edge[x]) for x in ("a","b","a_conn","b_conn")]
    return (a,b,ap,bp,str(edge["family"]))


def port_type(pid,port):
    return tuple(map(str,_part_info(pid).conns[port][:3]))


def orders(nodes, descriptors):
    groups=defaultdict(list)
    for node in nodes:
        groups[descriptors[node]].append(node)
    for parts in product(*(permutations(group) for _,group in sorted(groups.items()))):
        yield tuple(i for group in parts for i in group)


def motif_keys(graph, subset):
    edges=[edge_record(graph,e) for e in graph.edges if int(e["a"]) in subset and int(e["b"]) in subset]
    occupied={(a,ap) for a,b,ap,bp,joint in edges}|{(b,bp) for a,b,ap,bp,joint in edges}
    boundary={i:tuple(sorted(port_type(graph.part_ids[i],p) for p in range(len(_part_info(graph.part_ids[i]).conns))
                            if (i,p) not in occupied)) for i in subset}
    typed={i:(sum(i==a or i==b for a,b,*_ in edges),boundary[i]) for i in subset}
    molded={i:(graph.part_ids[i],typed[i]) for i in subset}
    inv={i:np.linalg.inv(graph.transforms[i]) for i in subset}

    def connection(order, exact):
        index={node:i for i,node in enumerate(order)}
        output=[]
        for a,b,ap,bp,joint in edges:
            x,y=(ap,bp) if exact else (port_type(graph.part_ids[a],ap),port_type(graph.part_ids[b],bp))
            edge=(*sorted(((index[a],x),(index[b],y))),joint)
            output.append(edge)
        return tuple(sorted(output))

    abstract=min((tuple(typed[i] for i in order),connection(order,False)) for order in orders(subset,typed))
    exact=min((tuple(graph.part_ids[i] for i in order),connection(order,True),
               tuple(tuple(np.rint((inv[order[0]]@graph.transforms[i])[:3].ravel()*1.e5).astype(int).tolist())
                     for i in order)) for order in orders(subset,molded))
    return digest(abstract),digest(exact)


def transfer_recipe(graph, subset):
    ingress=[]
    for e in graph.edges:
        a,b=int(e["a"]),int(e["b"])
        if (a in subset)==(b in subset):
            continue
        fwd=b in subset
        action=pose_command(graph,e,fwd)
        if action:
            host,root=(a,b) if fwd else (b,a)
            ingress.append((host,root,action[1]))
    for host,root,command in sorted(ingress):
        tree=[(root,None,command)]
        visited={root}
        while len(visited)<len(subset):
            choices=[]
            for e in graph.edges:
                a,b=int(e["a"]),int(e["b"])
                if a not in subset or b not in subset or ((a in visited)==(b in visited)):
                    continue
                fwd=a in visited
                mate=pose_command(graph,e,fwd)
                if mate:
                    first,child=(a,b) if fwd else (b,a)
                    choices.append((child,first,mate[1]))
            if not choices:
                break
            tree.append(min(choices))
            visited.add(tree[-1][0])
        if len(tree)==len(subset):
            roles={node:i for i,(node,_,_) in enumerate(tree)}
            return dict(host_mould=graph.part_ids[host],steps=[
                dict(pid=graph.part_ids[node],color=graph.colors[node],parent=roles.get(parent),command=cmd)
                for node,parent,cmd in tree])
    return None


def census(out):
    started=monotonic()
    public=read_rows(out/"train_public.jsonl")
    private={r["case_id"]:r for r in read_rows(out/"train_private_source.jsonl")}
    shelves={}
    exact=defaultdict(set)
    audits=[]
    for case in public:
        family=case["family_id"]
        source=private[case["case_id"]]
        # Source strength and identity replay are already certified at P0.
        state,receipts=replay(source["source_program"],np.eye(3),mechanics=False)
        assert state is not None and all(r["geometry"]=="PASS" for r in receipts)
        graph=state.graph
        per={}
        for size,groups,truncated in connected_subsets(family,graph):
            per[size]=(len(groups),truncated)
            for nodes in groups:
                abstract,instance=motif_keys(graph,nodes)
                row=shelves.setdefault(abstract,dict(size=size,families=set(),non_wheel=True,recipe=None,donor=None))
                row["families"].add(family)
                wheel=any(WHEEL.search(CAT.id_to_name[graph.part_ids[i]]) for i in nodes)
                row["non_wheel"] &= not wheel
                if row["recipe"] is None and not wheel:
                    row["recipe"]=transfer_recipe(graph,nodes)
                    if row["recipe"]:
                        row["donor"]=family
                exact[instance].add(family)
        audits.append(dict(family_id=family,sizes=per,geometry_replay=len(receipts)))
    candidates=sorted((key for key,v in shelves.items() if v["non_wheel"] and len(v["families"])>=5),
                      key=lambda key:(-len(shelves[key]["families"]),key))[:5]
    save_rows(out/"motif_families.jsonl",audits)
    save(out/"motif_support.json",dict(abstract={k:v|{"families":sorted(v["families"])} for k,v in shelves.items()},
                                      exact={k:sorted(v) for k,v in exact.items()},selected=candidates))
    binding=bind_motifs(out,candidates,shelves)
    return dict(train_families=len(public),summed_subsets={n:sum(row["sizes"][n][0] for row in audits) for n in (3,4,5)},
                truncated_family_sizes=sum(v[1] for row in audits for v in row["sizes"].values()),
                abstract_classes=len(shelves),exact_classes=len(exact),
                recurring_abstract=sum(len(v["families"])>=2 for v in shelves.values()),
                recurring_exact=sum(len(v)>=2 for v in exact.values()), binding=binding, seconds=monotonic()-started)


def bind_motifs(out, selected, shelves):
    reg=Registry()
    protected,_=protected_families()
    train={r["family_id"] for r in read_rows(out/"train_public.jsonl")}
    val={r["family_id"] for r in read_rows(out/"val_public.jsonl")}
    donors=[inventory(reg,g) for g in sorted(train|val|protected)]
    wide,_=archived_rows(WIDE)
    pool=[]
    exclusions=Counter()
    for family,seed in sorted(wide):
        if seed:
            continue
        if family in train|val|protected:
            exclusions["id"]+=1
            continue
        if any(conflict(inventory(reg,family),other) for other in donors):
            exclusions["inventory"]+=1
            continue
        pool.append((family,wide[family,seed]))
    cat=library()
    records=[]
    receipts=[]
    for family,row in pool[:20]:
        frame=row["rotation"] or IDENTITY
        case,private,reason=public_case(family,row["program"],frame)
        prefix=case["prefix"] if case else "".join(steps(row["program"])[:2])
        state,checks=replay(prefix,np.asarray(frame),mechanics=True)
        receipts.append(dict(family_id=family,prefix=prefix,frame=frame,goal_available=bool(case),prefix_replay=checks,
                             goal_unavailable=reason))
        for motif in selected:
            donor=shelves[motif]
            template=donor["recipe"]
            entry=dict(family_id=family,motif=motif,goal_available=bool(case),attempts=[],success=False,
                       exact_match=False,changed_mould=False,goal_met=None if case is None else False,
                       realizable_binding=False, reason=None)
            records.append(entry)
            if state is None or state.depth<2 or not template:
                entry["reason"]="no_qualified_receiver_prefix" if state is None or state.depth<2 else "no_typed_ingress_recipe"
                continue
            first=template["steps"][0]
            signature=binding_signature(first["command"])
            expected=case["goals"] if case else {}
            fits_goal=bool(case) and all(
                CAT.id_to_name[s["pid"]]==expected[role]["mould"] and (role=="A" or
                 s["parent"]==GOALS.index(expected[role]["parent"]) and s["command"].split()[0]==expected[role]["joint"])
                for role,s in zip(GOALS,template["steps"]))
            choices=[]
            from controlled import occupied_ports
            used=occupied_ports(state.graph)
            for host,pid in enumerate(state.graph.part_ids):
                for port, commands in cat.by_port(pid,first["pid"],first["command"].split()[0]).items():
                    if (host,port) in used:
                        continue
                    matches=[cmd for cmd in commands if binding_signature(cmd)==signature]
                    if matches:
                        choices.append((host,matches[0]))
            for host,command in choices[:8]:
                changed=state.graph.part_ids[host]!=template["host_mould"]
                entry["exact_match"]|=not changed and command==first["command"]
                current=state
                ledger=Ledger(float("inf"))
                sequence=[]
                checked=[]
                for i,s in enumerate(template["steps"]):
                    parent=host if i==0 else state.depth+s["parent"]
                    colour=expected[GOALS[i]]["colour"] if fits_goal and i<3 else CAT.code_to_color[s["color"]]
                    cmd=command if i==0 else s["command"]
                    action=f"{i2id(current.depth)} {CAT.id_to_name[s['pid']]} | {colour}\n{i2id(parent)} {cmd}\n"
                    sequence.append(action)
                    current,receipt=check_step(current,action,np.asarray(frame),ledger,mechanics=True)
                    checked.append(receipt)
                    if current is None:
                        break
                realized=len(checked)==len(template["steps"]) and all(s["geometry"]=="PASS" for s in checked)
                passed=current is not None and len(checked)==len(template["steps"])
                entry["realizable_binding"] |= realized
                entry["success"]|=passed
                entry["changed_mould"]|=passed and changed
                if fits_goal and len(checked)>=3 and all(s["accepted"] for s in checked[:3]):
                    entry["goal_met"]=True
                witness=None
                if passed:
                    again,receipt=replay(current.text,np.asarray(frame),mechanics=True)
                    assert again is not None and again.depth==current.depth
                    witness=dict(program=current.text,program_hash=digest(current.text),receipt=receipt)
                entry["attempts"].append(dict(host=host,command=command,changed_mould=changed,actions=sequence,
                                              checks=checked, mechanics=ledger.checks, realized=realized,witness=witness))
    save_rows(out/"motif_binding.jsonl",records)
    save_rows(out/"motif_recipient_replay.jsonl",receipts)
    return dict(recipient_families=len(pool[:20]),available=len(pool),exclusions=exclusions,
                unavailable_goals=sum(not r["goal_available"] for r in receipts),
                selected={key:dict(support=len(shelves[key]["families"]),size=shelves[key]["size"],
                    tested=sum(len(r["attempts"]) for r in records if r["motif"]==key),
                    receipts_exact=sum(r["exact_match"] for r in records if r["motif"]==key),
                    realizable_recipients=sum(r["realizable_binding"] for r in records if r["motif"]==key),
                    passing_recipients=sum(r["success"] for r in records if r["motif"]==key),
                    changed_mould_recipients=sum(r["changed_mould"] for r in records if r["motif"]==key),
                    goals_met=sum(r["goal_met"] is True for r in records if r["motif"]==key))
                          for key in selected}, overlap_ids=0,near_inventory_overlap=0)


def audit(out=OUT):
    bound=verify_registration(out)
    assert (out/"preflight.json").exists()
    identity=dict(code=fingerprint(SCRIPTS/"opportunity.py"), registration=bound)
    path=out/"audit.json"
    if path.exists():
        assert read(path)["binding"]==identity
        print("P1 saved audit verified",flush=True)
        return
    begin=monotonic()
    cues=cue_audit(out)
    print("P1 caption audit",cues["state_counts"],cues["family_counts"],flush=True)
    motifs=census(out)
    save(path,dict(binding=identity,captions=cues,motifs=motifs,seconds=monotonic()-begin))
    print("P1 motif census",motifs["abstract_classes"],motifs["binding"]["recipient_families"],flush=True)
