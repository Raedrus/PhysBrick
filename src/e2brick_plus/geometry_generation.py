"""Stage15 batched sampling and observed-graph conditioning for construction."""
from collections import OrderedDict
import time
import torch
from .dataset import graph_fingerprint
from .interface_decoder import nucleus_sample
from .interface_search import InterfaceConstruction, preserve_retained_edges


def generate_geometry_programs(decoder, tokenizer, features, prompt, config, seed, *, prompt_ids=None):
    """Native autoregression from text or an explicitly assembled token prompt."""
    torch.manual_seed(seed)
    ids = tokenizer.encode(prompt, add_special_tokens=False) if prompt_ids is None else prompt_ids
    if len(ids) + config['max_new_tokens'] > config['max_context_tokens']:
        return [], {'status': 'CONTEXT_OVERFLOW', 'seconds': 0., 'prompt_tokens': len(ids), 'generated_tokens': 0}
    tick = time.monotonic()
    device = next(decoder.language_model.parameters()).device
    n = config['samples_per_decision']
    sequences, done = [[] for _ in range(n)], [False] * n
    with torch.inference_mode():
        memory = decoder.memory(features) if features is not None else None
        result = decoder(torch.as_tensor([ids] * n, device=device), memory=memory, use_cache=True)
        cache, logits = result.past_key_values, result.logits[:, -1]
        for step in range(config['max_new_tokens']):
            tokens = nucleus_sample(logits, config['temperature'], config['top_p'])
            for i, token in enumerate(tokens.tolist()):
                if done[i]:
                    tokens[i] = tokenizer.eos_token_id
                    continue
                if token == tokenizer.eos_token_id:
                    done[i] = True
                    continue
                sequences[i].append(token)
                value = tokenizer.decode(sequences[i], skip_special_tokens=True)
                if value.endswith('END\n') or value.endswith('STOP\n'):
                    done[i] = True
            if all(done) or step + 1 == config['max_new_tokens']:
                break
            result = decoder(tokens[:, None], memory=memory, past_key_values=cache, use_cache=True)
            cache, logits = result.past_key_values, result.logits[:, -1]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return [{'text': tokenizer.decode(s, skip_special_tokens=True), 'tokens': len(s),
             'natural_or_control_EOS': done[i]} for i, s in enumerate(sequences)], {
        'status': 'GENERATED', 'seconds': time.monotonic() - tick,
        'prompt_tokens': len(ids), 'generated_tokens': sum(map(len, sequences)),
        'geometry_conditioned': features is not None,
    }


class GeometrySampler:
    """Same caption/scaffold prompt and sampling recipe across adaptive arms."""
    def __init__(self, model, tokenizer, bank, caption_vectors, config, *, feature_encoder=None, memory_off=False):
        self.model, self.tokenizer = model, tokenizer
        self.bank, self.caption_vectors, self.config = bank, caption_vectors, config
        self.feature_encoder, self.memory_off = feature_encoder, memory_off
        self.cache = OrderedDict()

    def __call__(self, graph, row, seed, max_chunk):
        import numpy as np
        from bricknet.tree import i2id
        from .forest_scaffold import aligned_scaffolds
        from .adaptive_construction import variable_chunk_prompt
        tick = time.monotonic()
        plans = aligned_scaffolds(graph, np.asarray(self.caption_vectors[row['caption']]), self.bank,
                                  row['case']['source_id'], row['case']['group_id'], maximum=1, retrieval_limit=3)
        prompt = variable_chunk_prompt(graph, row['caption'], plans[0].graph if plans else None, maximum=max_chunk)
        prefix = i2id(len(graph.part_ids))
        features = None
        if self.feature_encoder is not None and not self.memory_off:
            key = graph_fingerprint(graph)
            if key not in self.cache:
                self.cache[key] = self.feature_encoder.encode(graph)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            features = self.cache[key]
        preparation = time.monotonic() - tick
        samples, meta = generate_geometry_programs(self.model, self.tokenizer, features, prompt + prefix, self.config, seed)
        for sample in samples:
            sample['text'] = prefix + sample['text']
        meta.update(forced_continuation=True, scaffold_source=plans[0].source_id if plans else None,
                    state_preparation_seconds=preparation, memory_off=self.memory_off,
                    conditioning_graph=graph_fingerprint(graph) if features is not None else None)
        return samples, meta


class GeometryLegacyConstruction(InterfaceConstruction):
    """Historical checked search, with the shared Stage15 prompt/sampler.

    Keeps strict whole-program parsing at three parts and two-chunk planning.
    This is a contemporaneous controller comparison, not a replay of Stage14.
    """
    def __init__(self, *args, sampler, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampler = sampler

    def proposals(self, graph, row, seed, force=True):
        from .prefix_program import realize_program
        samples, meta = self.sampler(graph, row, seed, self.cfg['maximum_chunk_parts'])
        actions, seen, stops = [], set(), 0
        for index, sample in enumerate(samples):
            try:
                endpoint, receipt = realize_program(graph, sample['text'], self.root / 'data/resources',
                                                     self.cfg['maximum_chunk_parts'], self.cfg['maximum_state_parts'])
                sample['parse_receipt'] = receipt
                if endpoint is None:
                    stops += 1
                    continue
                endpoint = preserve_retained_edges(graph, endpoint)
                digest = graph_fingerprint(endpoint)
                if digest in seen:
                    sample['duplicate'] = True
                    continue
                seen.add(digest)
                actions.append({'graph': endpoint, 'text': sample['text'], 'sample_index': index})
            except Exception as exc:
                sample['parse_error'] = str(exc)
        meta.update(samples=samples, STOP_samples=stops, forced_continuation=force)
        self.counts['generation_seconds'] += meta['seconds']
        self.counts['generation_tokens'] += meta.get('generated_tokens', 0)
        return actions, meta, stops >= self.cfg['samples_per_decision'] / 2
