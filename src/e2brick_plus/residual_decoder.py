"""Integrated construction decoders with a zero-gated observed-state pathway.

No soft positions are inserted. All variants keep native text token positions,
and adapt the same Stage11 parent with rank16 LoRA. State memory changes the
hidden representation inside the decoder before its existing language head.
"""
from pathlib import Path
from types import SimpleNamespace
import time
import torch
from torch import nn
from .interface_decoder import nucleus_sample


class StateBridge(nn.Module):
    def __init__(self, mode, hidden_size=1024, width=128):
        super().__init__()
        assert mode in ('pooled', 'cross')
        self.mode, self.hidden_size, self.width = mode, hidden_size, width
        def project(d):
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width))
        self.ports, self.clauses, self.image = project(142), project(770), project(768)
        self.kind_embedding = nn.Parameter(torch.zeros(3, width))
        self.query = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        if mode == 'cross':
            self.attention = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
            self.mix = nn.Sequential(nn.Linear(width * 2, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
        else:
            self.mix = nn.Sequential(nn.Linear(width * 4, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
        self.output = nn.Linear(width, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(hidden_size))

    def encode(self, features):
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.gate.device)
        image = self.image(tensor(features['image'])[None]) + self.kind_embedding[0]
        clauses = self.clauses(tensor(features['clauses'])) + self.kind_embedding[1]
        ports = self.ports(tensor(features['ports'])) + self.kind_embedding[2]
        if self.mode == 'cross':
            return torch.cat([image, clauses, ports], dim=0)[None]
        mean = lambda x: x.mean(0, keepdim=True) if len(x) else torch.zeros_like(image)
        return torch.cat([image, mean(clauses), mean(ports)], dim=-1)[None]

    def forward(self, hidden, memory):
        if memory is None:
            return hidden
        query = self.query(hidden.float())
        if self.mode == 'cross':
            memory = memory.expand(hidden.shape[0], -1, -1)
            read, _ = self.attention(query, memory, memory, need_weights=False)
            mixed = self.mix(torch.cat([query, read], dim=-1))
        else:
            pooled = memory.expand(hidden.shape[0], hidden.shape[1], -1)
            mixed = self.mix(torch.cat([query, pooled], dim=-1))
        return hidden + (self.output(mixed) * self.gate.tanh()).to(hidden.dtype)


class ConstructionDecoder(nn.Module):
    """One generator API; observed features never become output token IDs."""
    def __init__(self, language_model, mode, width=128):
        super().__init__()
        self.language_model = language_model
        self.mode = mode
        self.bridge = None if mode == 'replay_lora' else StateBridge(mode, language_model.config.hidden_size, width).to('cuda')

    @property
    def core(self):
        m = self.language_model
        return m.get_base_model() if hasattr(m, 'get_base_model') else m

    def memory(self, features):
        return self.bridge.encode(features) if self.bridge is not None and features is not None else None

    def forward(self, input_ids, memory=None, past_key_values=None, use_cache=False, start=None):
        result = self.core.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        hidden = result.last_hidden_state
        if start is not None:
            hidden = hidden[:, start:-1]
        elif use_cache:
            hidden = hidden[:, -1:]
        if self.bridge is not None:
            hidden = self.bridge(hidden, memory)
        return SimpleNamespace(logits=self.core.lm_head(hidden), past_key_values=result.past_key_values)


def load_construction_decoder(root, parent_adapter, mode, checkpoint=None, train=False, seed=14):
    from peft import PeftModel, LoraConfig, get_peft_model
    from .prefix_decoder import load_decoder
    torch.manual_seed(seed)
    model, tok = load_decoder(root, parent_adapter)
    if checkpoint:
        model = PeftModel.from_pretrained(model, Path(checkpoint)/'adapter', is_trainable=train, local_files_only=True)
        if not train:
            model = model.merge_and_unload()
    elif train:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=[
            'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
            lora_dropout=0., bias='none', task_type='CAUSAL_LM'))
    decoder = ConstructionDecoder(model, mode)
    if checkpoint and decoder.bridge is not None:
        decoder.bridge.load_state_dict(torch.load(Path(checkpoint)/'bridge.pt', map_location='cuda', weights_only=True)['state_dict'])
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        decoder.train()
    else:
        decoder.eval()
    return decoder, tok


def supervised_logits(decoder, tok, text, target, features):
    prefix = tok.encode(text, add_special_tokens=False)
    ids = tok.encode(text+target, add_special_tokens=False)
    assert ids[:len(prefix)] == prefix
    token = torch.as_tensor([ids], device='cuda')
    result = decoder(token, memory=decoder.memory(features), start=len(prefix)-1)
    return result.logits[0].float(), token[0, len(prefix):]


def generate_construction_programs(decoder, tok, features, prompt, cfg, seed):
    torch.manual_seed(seed)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids)+cfg['max_new_tokens'] > cfg['max_context_tokens']:
        return [], {'status':'CONTEXT_OVERFLOW', 'seconds':0., 'prompt_tokens':len(ids)}
    tick = time.monotonic()
    n = cfg['samples_per_decision']
    with torch.inference_mode():
        memory = decoder.memory(features)
        result = decoder(torch.as_tensor([ids]*n, device='cuda'), memory=memory, use_cache=True)
        cache, logits = result.past_key_values, result.logits[:, -1]
        sequences, done = [[] for _ in range(n)], [False]*n
        for _ in range(cfg['max_new_tokens']):
            tokens = nucleus_sample(logits, cfg['temperature'], cfg['top_p'])
            for i, token in enumerate(tokens.tolist()):
                if done[i]:
                    tokens[i] = tok.eos_token_id
                    continue
                if token == tok.eos_token_id:
                    done[i] = True
                    continue
                sequences[i].append(token)
                value = tok.decode(sequences[i], skip_special_tokens=True)
                if value.endswith('END\n') or value.endswith('STOP\n'):
                    done[i] = True
            if all(done):
                break
            result = decoder(tokens[:, None], memory=memory, past_key_values=cache, use_cache=True)
            cache, logits = result.past_key_values, result.logits[:, -1]
    torch.cuda.synchronize()
    return [{'text':tok.decode(s, skip_special_tokens=True),'tokens':len(s),'natural_or_control_EOS':done[i]}
            for i,s in enumerate(sequences)], {'status':'GENERATED','seconds':time.monotonic()-tick,
            'prompt_tokens':len(ids),'soft_tokens':0,'generated_tokens':sum(map(len,sequences)),
            'typed_ports_consumed':len(features['ports']) if features else 0,
            'clauses_consumed':len(features['clauses']) if features else 0,'decoder_design':decoder.mode}
