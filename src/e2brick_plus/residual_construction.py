"""Stage14 proposal integration; checked planning is inherited unchanged."""
import numpy as np
from .interface_search import InterfaceConstruction, preserve_retained_edges
from .dataset import graph_fingerprint


class ResidualConstruction(InterfaceConstruction):
    def proposals(self, g, row, seed, force=True):
        from bricknet.tree import i2id
        from .prefix_program import prompt, realize_program
        from .forest_scaffold import aligned_scaffolds
        from .residual_decoder import generate_construction_programs
        if getattr(self, 'legacy', False):
            return super().proposals(g, row, seed, force)
        sid = row['case']['source_id']
        plans = aligned_scaffolds(g, np.asarray(self.mini[row['caption']]), self.bank, sid,
                                 row['case']['group_id'], maximum=1, retrieval_limit=3)
        base = prompt(g, row['caption'], plans[0].graph if plans else None)
        prefix = i2id(len(g.part_ids)) if force else ''
        f = self.features.encode(g, sid, self.visual) if self.model.bridge is not None and not getattr(self,'memory_off',False) else None
        samples, meta = generate_construction_programs(self.model, self.tok, f, base+prefix, self.decode, seed)
        actions, seen, stops = [], set(), 0
        for i,s in enumerate(samples):
            s['text'] = prefix+s['text']
            try:
                endpoint, receipt = realize_program(g, s['text'], self.root/'data/resources',
                    self.cfg['maximum_chunk_parts'], self.cfg['maximum_state_parts'])
                s['parse_receipt'] = receipt
                if endpoint is None:
                    stops += 1
                    continue
                endpoint = preserve_retained_edges(g, endpoint)
                digest = graph_fingerprint(endpoint)
                if digest in seen:
                    s['duplicate'] = True
                    continue
                seen.add(digest)
                actions.append({'graph':endpoint,'text':s['text'],'sample_index':i})
            except Exception as exc:
                s['parse_error'] = str(exc)
        meta.update(samples=samples,STOP_samples=stops,forced_continuation=force,
            scaffold_source=plans[0].source_id if plans else None,
            conditioning_graph=f['graph_sha256'] if f else None,port_ids=f['port_ids'] if f else [],
            memory_off=getattr(self,'memory_off',False),shared_decoder='explicit_KV_nucleus_v1')
        self.counts['generation_seconds'] += meta['seconds']
        self.counts['generation_tokens'] += meta.get('generated_tokens',0)
        return actions, meta, stops >= self.cfg['samples_per_decision']/2
