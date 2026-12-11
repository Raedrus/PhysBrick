"""Exact trie-based per-token OPSD teacher and reverse-KL loss (Pages 4-6)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CheckedMove:
    """One checked move (or EOS) in C(s) with reference token log-probabilities."""

    token_ids: tuple[int, ...]
    ref_token_logps: tuple[float, ...]
    label: str
    reward: float
    text: str = ""
    is_eos: bool = False


class TeacherTrie:
    """Exact prefix-trie computation of Z(u) and per-token teacher shifts log(Z(u*t))."""

    def __init__(
        self,
        moves: Sequence[CheckedMove],
        *,
        beta: float = 1.0,
        eps_z: float = 1e-8,
    ) -> None:
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        self.beta = float(beta)
        self.eps_z = float(eps_z)

        # Deduplicate identical token sequences (preserving the first occurrence).
        unique: dict[tuple[int, ...], CheckedMove] = {}
        for move in moves:
            toks = tuple(int(t) for t in move.token_ids)
            if not toks:
                continue
            if len(toks) != len(move.ref_token_logps):
                raise ValueError("token_ids and ref_token_logps length mismatch")
            if toks not in unique:
                unique[toks] = CheckedMove(
                    token_ids=toks,
                    ref_token_logps=tuple(float(x) for x in move.ref_token_logps),
                    label=move.label,
                    reward=float(move.reward),
                    text=move.text,
                    is_eos=move.is_eos,
                )

        # Drop any sequence that is a strict prefix of another checked sequence so C(s) is prefix-free.
        all_seqs = list(unique)
        prefix_free = [
            unique[seq]
            for seq in all_seqs
            if not any(other != seq and len(other) > len(seq) and other[: len(seq)] == seq for other in all_seqs)
        ]
        self.moves: tuple[CheckedMove, ...] = tuple(prefix_free)

        # Compute Z(u) = 1 + sum_{a extends u} pi_ref(a | s, u) * (exp(r(a)/beta) - 1)
        raw_sum: dict[tuple[int, ...], float] = {(): 0.0}
        children: dict[tuple[int, ...], set[int]] = {(): set()}
        for move in self.moves:
            toks = move.token_ids
            w = math.exp(move.reward / self.beta) - 1.0
            suffix_logp = 0.0
            for k in range(len(toks), -1, -1):
                u = toks[:k]
                raw_sum[u] = raw_sum.get(u, 0.0) + math.exp(suffix_logp) * w
                children.setdefault(u, set())
                if k > 0:
                    parent = toks[: k - 1]
                    children.setdefault(parent, set()).add(toks[k - 1])
                    suffix_logp += move.ref_token_logps[k - 1]

        self.z_map: dict[tuple[int, ...], float] = {
            u: max(self.eps_z, 1.0 + val) for u, val in raw_sum.items()
        }
        self.log_z_map: dict[tuple[int, ...], float] = {u: math.log(z) for u, z in self.z_map.items()}
        self.child_log_z: dict[tuple[int, ...], dict[int, float]] = {
            u: {t: self.log_z_map[u + (t,)] for t in sorted(kids)}
            for u, kids in children.items()
        }

    @property
    def z0(self) -> float:
        return self.z_map[()]

    def teacher_action_probs(self) -> dict[tuple[int, ...], float]:
        """Exact sequence-level teacher probabilities pi_T(a | s) for a in C(s)."""
        z0 = self.z0
        out = {}
        for move in self.moves:
            p_ref = math.exp(sum(move.ref_token_logps))
            out[move.token_ids] = p_ref * math.exp(move.reward / self.beta) / z0
        return out

    def kl_teacher_ref(self, *, exact_zero_fail: bool = True) -> float:
        """Closed-form KL(pi_T(. | s) || pi_ref(. | s)) across all moves (checked + untried).

        For untried moves, log(pi_T/pi_ref) = -log(Z0).
        If exact_zero_fail=True, moves labeled 'fail' have exp(r/beta)=0 with 0*(-inf)=0.
        """
        if not self.moves:
            return 0.0
        if exact_zero_fail:
            z0 = 1.0
            weighted_r = 0.0
            for move in self.moves:
                p_ref = math.exp(sum(move.ref_token_logps))
                if move.label == "fail":
                    z0 -= p_ref
                else:
                    exp_r = math.exp(move.reward / self.beta)
                    z0 += p_ref * (exp_r - 1.0)
                    weighted_r += p_ref * exp_r * (move.reward / self.beta)
            z0 = max(self.eps_z, z0)
            return max(0.0, weighted_r / z0 - math.log(z0))

        z0 = self.z0
        weighted_r = sum(
            math.exp(sum(m.ref_token_logps)) * math.exp(m.reward / self.beta) * (m.reward / self.beta)
            for m in self.moves
        )
        return max(0.0, weighted_r / z0 - math.log(z0))

    def kl_ref_teacher(self) -> float:
        """Closed-form forward KL(pi_ref(. | s) || pi_T(. | s)) under finite rewards."""
        if not self.moves:
            return 0.0
        expected_r = sum(math.exp(sum(m.ref_token_logps)) * (m.reward / self.beta) for m in self.moves)
        return max(0.0, self.log_z_map[()] - expected_r)

    def has_signal(self) -> bool:
        """True if at least one move has non-zero reward."""
        return any(m.reward != 0.0 for m in self.moves)


def build_teacher_trie(moves: Sequence[CheckedMove], *, beta: float = 1.0, eps_z: float = 1e-8) -> TeacherTrie:
    return TeacherTrie(moves, beta=beta, eps_z=eps_z)


def teacher_next_token_logprobs(
    ref_logits_row: torch.Tensor,
    prefix: tuple[int, ...],
    trie: TeacherTrie,
) -> torch.Tensor:
    """Compute exact log pi_T(. | s, u) for one prefix u from ref_logits_row of shape (V,)."""
    ref_logp = F.log_softmax(ref_logits_row.float(), dim=-1)
    kids = trie.child_log_z.get(prefix)
    if not kids:
        return ref_logp
    shifted = ref_logp.clone()
    idx = torch.tensor(list(kids.keys()), dtype=torch.long, device=shifted.device)
    vals = torch.tensor(list(kids.values()), dtype=shifted.dtype, device=shifted.device)
    shifted[idx] = shifted[idx] + vals
    return F.log_softmax(shifted, dim=-1)


def per_token_reverse_kl(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    move_tokens: Sequence[int],
    trie: TeacherTrie,
) -> torch.Tensor:
    """Exact per-token reverse KL(pi_theta(.|s,u) || pi_T(.|s,u)) over t in move_tokens.

    student_logits and ref_logits have shape (L, V) where L == len(move_tokens).
    Gradients flow strictly through student_logits.
    """
    length = len(move_tokens)
    if student_logits.shape[0] != length or ref_logits.shape[0] != length:
        raise ValueError(f"Expected {length} token steps, got {student_logits.shape[0]} / {ref_logits.shape[0]}")
    if length == 0:
        return student_logits.new_zeros((0,), dtype=torch.float32)

    student_logp = F.log_softmax(student_logits.float(), dim=-1)
    student_p = student_logp.exp()

    with torch.no_grad():
        ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
        teacher_logp = ref_logp.clone()
        prefix: tuple[int, ...] = ()
        for k in range(length):
            kids = trie.child_log_z.get(prefix)
            if kids:
                idx = torch.tensor(list(kids.keys()), dtype=torch.long, device=teacher_logp.device)
                vals = torch.tensor(list(kids.values()), dtype=teacher_logp.dtype, device=teacher_logp.device)
                teacher_logp[k, idx] = teacher_logp[k, idx] + vals
                teacher_logp[k] = F.log_softmax(teacher_logp[k], dim=-1)
            prefix = prefix + (int(move_tokens[k]),)

    kl_per_token = (student_p * (student_logp - teacher_logp)).sum(dim=-1)
    return kl_per_token.clamp_min(0.0)
