"""Width-128 episode-conditioned relational ranking of native candidate programs."""
from dataclasses import dataclass
import time

from bricknet.tree import ParseError
import numpy as np
import torch
from torch import nn

from .adaptive_construction import pair_boundaries, variable_chunk_prompt
from .decisions import graph_payload, subgraph
from .future_construction import FutureConstruction, edit_features, first_site
from .geometry_decoder import GeometryMemoryEncoder
from .interface_generation import exposed_ports
from .interface_search import preserve_retained_edges
from .prefix_program import realize_program

ROLES = ('observed', 'episode_before', 'episode_attempt', 'episode_repair',
         'retained', 'candidate', 'removed', 'reopened', 'blocked')


@dataclass
class Candidate:
    program: str
    cut: int
    base: object
    endpoint: object
    boundaries: tuple
    site: tuple | None
    removed: tuple
    reopened: tuple
    blocked: tuple
    synthetic_end: bool


def realize_candidate(current, program, cut, protected_parts, resources, synthetic_end=False):
    n = len(current.part_ids)
    if not 0 <= cut <= n-protected_parts:
        raise ValueError('cut would remove protected parts')
    base = subgraph(current, range(n-cut)) if cut else current
    boundaries = pair_boundaries(program,6)
    if not boundaries or boundaries[-1]['text'].strip() != program.strip():
        raise ValueError('candidate requires a complete native program')
    endpoint, path = base, []
    for boundary in boundaries:
        child,_ = realize_program(base,boundary['text'],resources,maximum=6,max_parts=48)
        endpoint = preserve_retained_edges(endpoint,child)
        path.append(endpoint)
    before, retained, after = map(lambda g: set(exposed_ports(g)), (current, base, endpoint))
    return Candidate(program, cut, base, endpoint, tuple(path), first_site(base, program),
                     tuple(range(n-cut, n)), tuple(sorted(retained-before)),
                     tuple(sorted(retained-after)), synthetic_end)


def history_text(episode):
    if episode is None:
        return 'none'
    program = ' / '.join(episode['program'].strip().splitlines()[:-1])
    observed = episode['observed_checker']
    diagnosis = observed['reason']
    repair = episode.get('repair_program')
    repair = ' / '.join(repair.strip().splitlines()[:-1]) if repair else 'unavailable'
    caption = episode['caption']
    later = episode.get('observed_repair')
    later_text = f'\nAfter repair: {later["status"]} {later["reason"]}' if later else ''
    return (f'Past goal: {caption}\nPast action: {program}\nObserved: {observed["status"]} {diagnosis}\n'
            f'Past repair: {repair}' + later_text)


def conditioned_prompt(base, caption, episode, site, cut, maximum, tokenizer=None, length_with=None):
    prompt = variable_chunk_prompt(base, caption, None, maximum)
    site_label = 'fresh ground' if site is None else f'part {site[0]}, port {site[1]}'
    context = f'EDIT {site_label}; restore {cut} generated parts\nEXPERIENCE\n{history_text(episode)}'
    prefix, suffix = prompt.split('\nSCAFFOLD\nnone\n', 1)
    value = prefix + '\n' + context + '\nSCAFFOLD\nnone\n' + suffix
    if length_with is not None:
        count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
        other = conditioned_prompt(base, caption, length_with, site, cut, maximum)
        gap = count(other)-count(value)
        if gap > 0:
            before, ending = value.rsplit('\nNEXT\n', 1)
            for n in range(max(1,gap-2), gap+5):
                padded = before + ' .' * n + '\nNEXT\n' + ending
                if count(padded) == count(other):
                    return padded
    return value


class Inputs:
    """Encode full captions with the frozen BrickNet-adapted Qwen stack."""
    def __init__(self, language, tokenizer, geometry):
        self.language, self.tokenizer, self.geometry = language, tokenizer, geometry
        self.texts = {}

    def text(self, value):
        if value not in self.texts:
            ids = self.tokenizer.encode(value, add_special_tokens=False)
            if not ids:
                raise ValueError('empty text')
            device = next(self.language.parameters()).device
            with torch.no_grad():
                vector = self.language.model(torch.tensor([ids], device=device), use_cache=False).last_hidden_state[0]
            self.texts[value] = (ids, vector.detach().float().cpu())
        return self.texts[value]

    def prepare(self, graph, caption, episode, candidate=None, mechanics=None):
        from .decisions import graph_from_payload
        def role(name, body, nodes=(), ports=(), site=None):
            record = dict(self.geometry.encode(body))
            ids = tuple(tuple(p) for p in record['port_ids'])
            record['selected_entities'] = [*nodes, *(len(body.part_ids)+ids.index(p) for p in ports if p in ids)]
            from bricknet.graph import _part_info
            record['site'] = site
            record['affected_ports'] = []
            for n,p in ports:
                info = _part_info(body.part_ids[n])
                transform = body.transforms[n] @ info.frames[p]
                kinds = ('stud','hinge','axle','ball','fixed')
                kind = info.conns[p][0]
                record['affected_ports'].append([*(transform[:3,3]/100.),
                       *transform[:3,:3].ravel(),*[float(kind==k) for k in kinds]])
            return name, record

        graphs = [role('observed', graph)]
        episode_text = self.text(history_text(episode)) if episode is not None else None
        if episode is not None:
            for field, name in [('parent_graph','episode_before'),('attempt_graph','episode_attempt'),
                                ('repair_graph','episode_repair')]:
                if episode.get(field) is not None:
                    graphs.append(role(name,graph_from_payload(episode[field])))
        if candidate is not None:
            graphs.extend([
                role('retained',candidate.base), role('candidate',candidate.endpoint,
                    nodes=range(len(candidate.base.part_ids),len(candidate.endpoint.part_ids)),site=candidate.site)
            ])
            if candidate.removed:
                graphs.append(role('removed', graph, nodes=candidate.removed))
            if candidate.reopened:
                graphs.append(role('reopened', candidate.base, ports=candidate.reopened))
            if candidate.blocked:
                # Consumed ports are embedded in their pre-attachment geometry.
                graphs.append(role('blocked', candidate.base, ports=candidate.blocked))
        receipt = mechanics or {}
        value = receipt.get('physics',{}).get('connector_load',{}).get('minimum_capacity_multiplier')
        profile = receipt.get('mechanics_profile')
        known = [float(value or 0), float(value is not None), float(profile=='articulated_ideal_v1'),
                 float(profile=='finite_wrench_v1'), float(profile is not None),
                 float(receipt.get('status')=='PASS'), float(receipt.get('status') in ('PASS','FAIL')),
                 float(receipt.get('ground_contacts') or 0)/128.,
                 float(receipt.get('ground_contacts') is not None)]
        operation = np.zeros(8,np.float32)
        if candidate is not None:
            root = graph.transforms[:, :3, 3]
            center = (root.max(0)+root.min(0))/2
            proposed = candidate.endpoint.transforms[len(candidate.base.part_ids):,:3,3].mean(0)
            operation[:3] = (proposed-center)/100.
            operation[3] = candidate.cut/6.
            operation[4:7] = [len(candidate.reopened)/64.,len(candidate.blocked)/64.,len(candidate.boundaries)/6.]
            operation[7] = float(candidate.site is not None)
        return dict(caption=self.text(caption), episode=episode_text, graphs=graphs, mechanics=known,
                    operation=operation, cut=0 if candidate is None else candidate.cut,
                    episode_id=None if episode is None else episode['id'])


class DecisionModel(nn.Module):
    def __init__(self, text_width, *, pooled=False, width=128):
        super().__init__()
        self.pooled = pooled
        self.graph = GeometryMemoryEncoder(width, 2)
        self.text = nn.Sequential(nn.LayerNorm(text_width), nn.Linear(text_width,width))
        self.tokens = nn.Parameter(torch.zeros(2,width))
        self.null = nn.Parameter(torch.zeros(width))
        self.role_embedding = nn.Embedding(len(ROLES)+3,width)
        self.attributes = nn.Linear(6,width)
        self.port_detail = nn.Linear(17,width)
        self.operation = nn.Sequential(nn.Linear(8,width),nn.SiLU(),nn.Linear(width,width))
        self.mechanics = nn.Linear(10,width)
        self.attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.position = nn.Parameter(torch.zeros(width))
        self.mix = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU())
        self.pool = nn.Linear((len(ROLES)+4)*width,width)
        self.utility = nn.Linear(width,1)
        self.edit = nn.Linear(width,1)
        self.physical = nn.Linear(width,1)

    def encode_graph(self, record, mode, cache):
        device = self.tokens.device
        key = record['graph_sha256']
        if key not in cache:
            if self.pooled:
                a = torch.as_tensor(record['nodes'], device=device)
                b = torch.as_tensor(record['ports'], device=device)
                base = self.graph.norm(torch.cat((self.graph.nodes(a)+self.graph.kind[0],
                                                  self.graph.ports(b)+self.graph.kind[1])))
            else:
                base = self.graph(record)[0]
            cache[key] = base
        base = cache[key]
        frame = np.asarray(record['frame']['origin_and_axes_world'])
        world = record['positions'] @ frame[:3,:3].T + frame[:3,3]/100.
        n = len(world)
        selection = np.zeros((n,1),np.float32)
        ids = record['selected_entities']
        if ids:
            selection[ids] = 1
        # World-frame position plus explicit site and role markers survive pooling.
        attrs = np.column_stack((world,selection,np.zeros((n,2),np.float32)))
        if record['site'] is not None:
            body, port = record['site']
            attrs[body,4:] = [1., port/128.]
        tagged = base+self.attributes(torch.as_tensor(attrs,dtype=torch.float32,device=device))
        if mode in ('reopened','blocked'):
            details = self.port_detail(torch.as_tensor(record['affected_ports'],dtype=torch.float32,
                                                       device=device).reshape(-1,17))
            return torch.cat((tagged[ids],details),dim=0)
        if mode == 'removed':
            return tagged[ids]
        if mode == 'candidate' and ids:
            return torch.cat((tagged,tagged[ids]),dim=0)
        return tagged

    def representation(self, inputs, *, utility=False, cache=None):
        cache = {} if cache is None else cache
        device = self.tokens.device
        null = self.null[None]
        caption = self.text(inputs['caption'][1].to(device))
        episode = null if inputs['episode'] is None else self.text(inputs['episode'][1].to(device))
        mechanics = self.mechanics(torch.tensor([*inputs['mechanics'],inputs['cut']/44.],device=device))[None]
        graphs = {mode:self.encode_graph(graph,mode,cache) for mode,graph in inputs['graphs']}
        context = [caption,episode,mechanics,*[graphs.get(mode,null) for mode in ROLES]]
        operation = torch.as_tensor(inputs['operation'],device=device)
        token = self.tokens[0] if utility else self.tokens[1]+self.operation(operation)
        if self.pooled:
            value = token + self.pool(torch.cat([token,*[x.mean(0) if len(x) else null[0] for x in context]]))
        else:
            memory = torch.cat([part + self.role_embedding.weight[i] for i,part in enumerate(context) if len(part)])[None]
            # A caption/current-state read conditions each subsequent episode/candidate read.
            observed = [caption + self.role_embedding.weight[0],graphs['observed']+self.role_embedding.weight[3]]
            query = token[None,None]
            initial = torch.cat(observed)[None]
            query = query + self.attention(query,initial,initial,need_weights=False)[0]
            value = (query+self.attention(query,memory,memory,need_weights=False)[0])[0,0]
        return self.mix(value)

    def forward(self, inputs, *, utility=False, cache=None):
        value = self.representation(inputs, utility=utility, cache=cache)
        if utility:
            return self.utility(value).squeeze(-1) if inputs['episode'] is not None else value.sum()*0.
        return self.edit(value).squeeze(-1), self.physical(value).squeeze(-1)


class OldDecision(nn.Module):
    """Earlier keyword/geometry MLP, refit with a fixed budget coordinate."""
    def __init__(self, width):
        super().__init__()
        self.edit = nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,2))

    @staticmethod
    def features(graph,candidate,protected,caption):
        option = ('restore',candidate.cut) if candidate.cut else ('extend',candidate.site)
        return edit_features(graph, option, 0, len(graph.part_ids)-protected,caption)

    def forward(self, x):
        values = self.edit(torch.as_tensor(x,dtype=torch.float32,device=next(self.parameters()).device))
        return values[0],values[1]


class NextConstruction(FutureConstruction):
    """Decision-time episode selection and verified native completion/installation."""
    def construct_ranked(self, protected, start, row, seeds, options, model, inputs, episode_candidates,
                         completion, *, fixed_episode=..., max_rounds=1, episode_policy=None):
        self.protected = protected
        self._assert_retained(protected,start)
        self.start_visual_budget(self.visual,0)
        self.initial = self._check(start,'INITIAL_QUALIFICATION')
        if self.initial is None or self.initial['status'] != 'PASS':
            return self.finish(start,start,row,[],[],'UNQUALIFIED')
        self.initial['installed'] = True
        current, events, commits = start, [], []
        for j in range(max_rounds):
            if not self.available():
                return self.finish(start,current,row,commits,events,'BUDGET')
            mechanics = self.initial['receipt'] if not commits else self.operation_trace[commits[-1]['check_ids'][-1]]['receipt']
            started = time.monotonic()
            cache = {}
            selection = None
            with torch.inference_mode():
                if episode_policy is not None:
                    episode, selection = episode_policy(current, protected, row, mechanics,
                        self.max_checks-self.counts['checker_requests'], episode_candidates, cache)
                else:
                    utility = [(e['id'],float(model(inputs.prepare(current,row['caption'],e,mechanics=mechanics),
                                               utility=True,cache=cache))) for e in episode_candidates]
                    usable = [(gain,-i,e) for i,(e,(_,gain)) in enumerate(zip(episode_candidates,utility)) if gain > 0.]
                    episode = max(usable)[2] if usable else None
            if selection is not None:
                utility = selection['predictions']
            if fixed_episode is not ...:
                episode = fixed_episode
            self.counts['retrieval_seconds'] += time.monotonic()-started
            proposals = options(current,row,episode,seeds[j])
            sampled, generation = proposals
            self.counts['proposal_tokens'] += generation.get('generated_tokens',0)
            started = time.monotonic()
            valid = []
            for candidate in sampled:
                with torch.inference_mode():
                    features = inputs.prepare(current,row['caption'],episode,candidate,mechanics)
                    score, physical = model(features,cache=cache)
                valid.append((float(score),float(torch.sigmoid(physical)),candidate))
            valid.sort(key=lambda x:-x[0])
            self.counts['candidate_encoding_seconds'] += time.monotonic()-started
            event = {'episode': None if episode is None else episode['id'],'utility':utility,
                     'parent':graph_payload(current),'proposals':generation,
                     'ranked':[{'program':c.program,'cut':c.cut,'site':c.site,'score':s,'physical':p}
                               for s,p,c in valid],'completions':[]}
            if selection is not None:
                event['episode_decision'] = selection
            events.append(event)
            committed = False
            for provisional_score,_,candidate in valid:
                base, removals = self.remove(current,candidate.cut,self.max_checks)
                if base is None:
                    continue
                proposed, metadata = completion(base,row,episode,candidate,seeds[j])
                self.counts['completion_tokens'] += metadata.get('generated_tokens',0)
                alternates = []
                for proposal in proposed:
                    try:
                        actual = realize_candidate(current,proposal['text'],candidate.cut,len(protected.part_ids),
                                                   self.root/'data/resources',proposal['synthetic_END'])
                    except (ParseError, KeyError, ValueError, TypeError, IndexError):
                        continue
                    if actual.site != candidate.site:
                        continue
                    with torch.inference_mode():
                        score,_ = model(inputs.prepare(current,row['caption'],episode,actual,mechanics),cache=cache)
                    alternates.append((float(score),actual))
                alternates.append((provisional_score,candidate))
                decision = {'native':metadata,'rescored':[(s,c.program) for s,c in alternates]}
                event['completions'].append(decision)
                for score, actual in sorted(alternates,key=lambda x:-x[0]):
                    previous, ids = base, []
                    for child in actual.boundaries:
                        checked = self._check(child,'ADD',parent=previous,
                            context={'episode':event['episode'],'score':score,'cut':actual.cut})
                        if checked is None or checked['status']!='PASS':
                            break
                        ids.append(checked['check_id'])
                        previous = child
                    if graph_payload(previous)!=graph_payload(actual.endpoint):
                        continue
                    action = {'graph':previous,'text':actual.program,'check_ids':ids,
                              'quality':self._score(previous,row),'prompt':metadata['prompt'],
                              'boundary_receipt':{'synthetic_END':actual.synthetic_end}}
                    current = self.install(current,base,action,removals,row,commits)
                    decision['installed_program'] = actual.program
                    decision['installed_from'] = 'native_completion' if any(actual.program==p['text'] for p in proposed) else 'provisional'
                    committed = True
                    break
                if committed:
                    break
            if not committed:
                reason = 'NO_CHECKED_EDIT' if self.available() else 'BUDGET'
                return self.finish(start,current,row,commits,events,reason)
        return self.finish(start,current,row,commits,events,'HORIZON')
