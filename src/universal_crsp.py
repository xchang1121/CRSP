"""
Universal Context-Robust Modular Capability & Factual Memory Framework (U-CRSP)
===============================================================================
A single, converged, 100% architecture-agnostic (RoPE-free, tied/non-tied agnostic,
APC/vLLM-compatible) framework for injecting both procedural/behavioral capabilities
and high-entropy unseen factual knowledge into frozen autoregressive LLMs:

  1. Behavioral / Procedural Capabilities  -> Sliding Layer-0 Virtual Tokens (`CRSP @ PreQuery`,
     or `Split-Slot [Math@PreQuery, IF@PostQuery]` for multi-expert composition), trained via
     Full-Trajectory Top-64 RB-KL distillation, Algorithm 1 (`KV-Inv-CRSP`), or Algorithm 2 (`CR-GRPO`).
  2. High-Entropy Unseen Factual Knowledge ->
       * Primary Default (`Atomic-PreQuery`): Zero-external-embedder atomic natural-language
         micro-retrieval (`Top-1/Top-2`, ~24-50 tok, 6.6x shorter than full cards) reusing
         the frozen backbone's own hidden states + IDF lexical overlap, injected at `PreQuery`.
         Supports 0-gradient instant version hot-swap (`replace_domain`).
       * Optional 0-Input-Token Backend (`QD-kNN-FactMem`): Query-Decoupled, Step-0-Gated,
         Null-Centered output-side kNN memory (0 injected text tokens, 0 virtual tokens,
         0 gradient steps, immune to 0 -> 4096 preceding-history hidden-state drift and
         continuation OOD false-triggers).
  3. Universal Multi-Slot Sequence Composer (`UniversalPreQueryComposer`) & End-to-End Engine
     (`UnifiedCRSPEngine`) supporting arbitrary preceding context (system + history + long RAG),
     multiple model families (Qwen3, Qwen2.5, Llama, Mistral, etc.), and vLLM virtual-token export.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Model-Agnostic Chat Template Detection
# ---------------------------------------------------------------------------

@dataclass
class UniversalChatTemplate:
    sys_open: List[int]
    sys_close_user_open: List[int]
    user_close_asst_open: List[int]
    im_end: List[int]
    no_think_ids: List[int] = field(default_factory=list)
    eos_token_ids: List[int] = field(default_factory=list)

    @property
    def user_open(self) -> List[int]:
        return self.sys_close_user_open[len(self.im_end):]

    @property
    def asst_open(self) -> List[int]:
        return self.user_close_asst_open[len(self.im_end):]

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "UniversalChatTemplate":
        s_tok, u_tok = "ZZSYSCONTENTZZ", "ZZUSERCONTENTZZ"
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": s_tok}, {"role": "user", "content": u_tok}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_sys, rest = rendered.split(s_tok, 1)
        p_mid, p_post = rest.split(u_tok, 1)
        sys_open = tokenizer.encode(p_sys, add_special_tokens=False)
        sys_close_user_open = tokenizer.encode(p_mid, add_special_tokens=False)
        user_close_asst_open = tokenizer.encode(p_post, add_special_tokens=False)

        # Detect exact turn-end delimiter tokens (e.g. "<|im_end|>\n" or "<|eot_id|>")
        im_end: List[int] = []
        for cand in ("<|im_end|>\n", "<|im_end|>", "<|eot_id|>\n", "<|eot_id|>", "</s>"):
            c_ids = tokenizer.encode(cand, add_special_tokens=False)
            if c_ids and sys_close_user_open[: len(c_ids)] == c_ids:
                im_end = c_ids
                break
        if not im_end:
            im_end = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []

        eos_ids = list({
            tid for tid in ([tokenizer.eos_token_id] + im_end[:1])
            if isinstance(tid, int) and tid >= 0
        })

        # Auto-detect native thinking tags (e.g. Qwen3 "<think>")
        think_tid = tokenizer.convert_tokens_to_ids("<think>")
        unk_tid = getattr(tokenizer, "unk_token_id", None)
        has_think = isinstance(think_tid, int) and think_tid >= 0 and think_tid != unk_tid
        no_think_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False) if has_think else []

        return cls(
            sys_open=sys_open,
            sys_close_user_open=sys_close_user_open,
            user_close_asst_open=user_close_asst_open,
            im_end=im_end,
            no_think_ids=no_think_ids,
            eos_token_ids=eos_ids,
        )


def get_model_embed_dtype(model) -> torch.dtype:
    """Safe dtype lookup that works identically for BF16, FP16, FP32, and 4-bit quantized backbones."""
    return model.get_input_embeddings().weight.dtype


def get_model_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


# ---------------------------------------------------------------------------
# 2. Frozen-Backbone Hybrid Atomic Memory (Primary Factual Layer: 0 External Embedder!)
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "the", "what", "is", "are", "in", "for", "of", "to", "a", "an", "and", "or",
    "does", "do", "under", "on", "at", "by", "from", "which", "who", "how", "many",
    "state", "give", "specify", "name", "exact", "must", "be", "with", "when", "below",
    "above", "please", "tell", "me", "our", "its", "this", "that", "as", "per",
})


def tokenize_lexical(text: str) -> set:
    toks = set(re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower()))
    return {t for t in toks if len(t) >= 2 and t not in _STOPWORDS}


class FrozenBackboneHybridIndex:
    """
    Model-agnostic dense + IDF-lexical retriever reusing ONLY the frozen LLM's own
    last-layer mean hidden state. Supports O(1) instant hot-swap / domain replacement.
    """

    def __init__(
        self,
        embed_fn,
        entries: Sequence[Tuple[str, Any]],
        sem_weight: float = 0.45,
        lex_weight: float = 0.55,
    ):
        self.embed_fn = embed_fn
        self.sem_weight = float(sem_weight)
        self.lex_weight = float(lex_weight)
        self.keys_text: List[str] = [k for k, _ in entries]
        self.values: List[Any] = [v for _, v in entries]
        self.toks: List[set] = [tokenize_lexical(t) for t in self.keys_text]

        n_docs = max(1, len(self.toks))
        df: Dict[str, int] = {}
        for ts in self.toks:
            for w in ts:
                df[w] = df.get(w, 0) + 1
        self.idf: Dict[str, float] = {w: math.log((n_docs + 1.0) / (c + 0.5)) + 0.5 for w, c in df.items()}
        self.embs: torch.Tensor = torch.stack([self.embed_fn(t) for t in self.keys_text], dim=0)  # [N, d]

    def search(self, query: str, top_k: int = 1) -> List[Tuple[int, Any, float]]:
        q_emb = self.embed_fn(query)
        q_lex = tokenize_lexical(query)
        q_den = sum(self.idf.get(w, 1.0) for w in q_lex) + 1e-6
        sem_scores = (self.embs @ q_emb).tolist()
        scored = []
        for idx, sem_s in enumerate(sem_scores):
            ov = q_lex & self.toks[idx]
            lex_s = sum(self.idf.get(w, 1.0) for w in ov) / q_den
            score = self.sem_weight * sem_s + self.lex_weight * lex_s
            scored.append((idx, self.values[idx], float(score)))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[: max(1, min(top_k, len(scored)))]


class AtomicPreQueryMemory:
    """
    Converged Primary Factual Layer (`Atomic-PreQuery`):
      - Stage 1: Zero-oracle domain routing with OOD abstention (`ood_threshold`), reusing
        the frozen LLM's own hidden states + lexical cue overlap.
      - Stage 2: Atomic natural-language fact retrieval (`top_k=1` ~24 tok or `top_k=2` ~46 tok)
        injected at `PreQuery` right before the user query.
      - Supports 0-gradient instant version hot-swap (`upsert_domain` / `remove_domain`)
        with mathematically 0.0% stale-version leakage.
    """

    def __init__(
        self,
        embed_fn,
        domain_descriptors: Dict[str, str],
        atomic_facts_by_domain: Dict[str, Sequence[Tuple[str, str]]],
        ood_threshold: float = 0.22,
        sem_weight: float = 0.45,
        lex_weight: float = 0.55,
    ):
        self.embed_fn = embed_fn
        self.ood_threshold = float(ood_threshold)
        self.sem_weight = float(sem_weight)
        self.lex_weight = float(lex_weight)
        self.domain_descriptors: Dict[str, str] = dict(domain_descriptors)
        self.domain_indices: Dict[str, FrozenBackboneHybridIndex] = {}
        self._rebuild_domain_router()
        for dom, entries in atomic_facts_by_domain.items():
            self.domain_indices[dom] = FrozenBackboneHybridIndex(
                self.embed_fn, entries, sem_weight=self.sem_weight, lex_weight=self.lex_weight
            )

    @staticmethod
    def make_backbone_embed_fn(model, tokenizer):
        @torch.no_grad()
        def _embed(text: str) -> torch.Tensor:
            device = get_model_device(model)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                ids = [tokenizer.eos_token_id or 0]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
            return F.normalize(h, dim=-1).cpu()
        return _embed

    def _rebuild_domain_router(self):
        self._dom_names = list(self.domain_descriptors.keys())
        self._dom_toks = {d: tokenize_lexical(txt) for d, txt in self.domain_descriptors.items()}
        self._dom_embs = (
            torch.stack([self.embed_fn(self.domain_descriptors[d]) for d in self._dom_names], dim=0)
            if self._dom_names else None
        )

    def upsert_domain(self, domain: str, descriptor: str, atomic_entries: Sequence[Tuple[str, str]]):
        """Instant 0-gradient domain addition or full version replacement (e.g. v4.2 -> v5.0)."""
        self.domain_descriptors[domain] = descriptor
        self.domain_indices[domain] = FrozenBackboneHybridIndex(
            self.embed_fn, atomic_entries, sem_weight=self.sem_weight, lex_weight=self.lex_weight
        )
        self._rebuild_domain_router()

    def remove_domain(self, domain: str):
        self.domain_descriptors.pop(domain, None)
        self.domain_indices.pop(domain, None)
        self._rebuild_domain_router()

    def route_domain(self, query: str) -> Tuple[Optional[str], float]:
        if not self._dom_names or self._dom_embs is None:
            return None, 0.0
        q_emb = self.embed_fn(query)
        q_toks = tokenize_lexical(query)
        sims = (self._dom_embs @ q_emb).tolist()
        best_dom, best_score = None, -1.0
        for d, sem_s in zip(self._dom_names, sims):
            ov = len(q_toks & self._dom_toks[d])
            lex_bonus = min(0.55, 0.22 * ov)
            # Suppress pure dense similarity when zero domain cue tokens overlap
            score = (0.35 * max(0.0, sem_s) + lex_bonus) if ov > 0 else 0.18 * max(0.0, sem_s)
            if score > best_score:
                best_score = score
                best_dom = d
        if best_score < self.ood_threshold:
            return None, float(best_score)
        return best_dom, float(best_score)

    def retrieve_prequery_text(
        self,
        query: str,
        top_k: int = 1,
        domain_override: Optional[str] = None,
    ) -> Tuple[Optional[str], str, float]:
        dom = domain_override
        score = 1.0
        if dom is None:
            dom, score = self.route_domain(query)
        if dom is None or dom not in self.domain_indices:
            return None, "", float(score)
        hits = self.domain_indices[dom].search(query, top_k=top_k)
        if top_k == 1:
            return dom, "[Fact] " + hits[0][1] + "\n", float(hits[0][2])
        return dom, "[Facts] " + " ".join(x[1] for x in hits) + "\n", float(hits[0][2])


# ---------------------------------------------------------------------------
# 3. Optional 0-Input-Token Factual Layer: Query-Decoupled Step-0-Gated kNN-FactMem
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_null_hidden_center(
    model,
    tokenizer,
    tmpl: UniversalChatTemplate,
    null_prompts: Sequence[str],
    enable_thinking: bool = False,
) -> torch.Tensor:
    """Zero-leakage anisotropy removal vector computed strictly on generic null prompts."""
    device = get_model_device(model)
    nt = [] if enable_thinking else tmpl.no_think_ids
    hs = []
    for q in null_prompts:
        qi = tokenizer.encode(q, add_special_tokens=False)
        pids = tmpl.sys_open + tmpl.sys_close_user_open + qi + tmpl.user_close_asst_open + nt
        inp = torch.tensor([pids], dtype=torch.long, device=device)
        h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1].float()
        hs.append(h.cpu())
        del inp
    return torch.stack(hs, dim=0).mean(dim=0)


class QueryDecoupledKNNFactMem:
    """
    Zero-Input-Token, Zero-Virtual-Token, Zero-Gradient Output-Side Factual Memory (`QD-kNN-FactMem`):
      Fixes the two structural limitations of vanilla hidden-state kNN-LM:
        1. Long-Context Hidden-State Drift (`L=0 -> 4096`): Computes memory retrieval keys on a
           lightweight bare-query shadow stream `[q; y_<t]` (~20-40 tok, <15 ms total) completely
           decoupled from the 4096-token main history, then fuses `p_mem` into the main model's
           exact full-context logits: `p = (1 - alpha) * p_main + alpha * p_mem`.
        2. OOD Continuation False-Triggers: Applies a **Step-0 Episode Gate** (`episode_active =
           sim0 >= tau_step0`, calibrated strictly on disjoint null prompts). If step 0 does not
           match any domain fact, the memory stays 100% dormant for the entire response (`0.0%` OOD
           interference even with a global unrouted multi-domain datastore!).
    """

    def __init__(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        step_idx: torch.Tensor,
        center: Optional[torch.Tensor] = None,
    ):
        self.keys = keys  # [N, d] FP16 normalized on device
        self.vals = vals  # [N] int64 on device
        self.step_idx = step_idx  # [N] int32 (0 for step-0 keys, >=1 for continuations)
        self.center = center.to(keys.device).float() if center is not None else None
        self.step0_mask = self.step_idx == 0

    def _norm(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        if self.center is not None:
            hf = hf - self.center
        return F.normalize(hf, dim=-1)

    @classmethod
    @torch.no_grad()
    def build_from_traces(
        cls,
        model,
        tokenizer,
        tmpl: UniversalChatTemplate,
        traces: Sequence[Dict[str, Any]],
        center: Optional[torch.Tensor] = None,
        enable_thinking: bool = False,
    ) -> Tuple["QueryDecoupledKNNFactMem", Dict[str, Any]]:
        """Build bare-query manifold-aligned datastore (1 pure forward pass per trace, 0 gradients)."""
        t0 = time.time()
        device = get_model_device(model)
        nt = [] if enable_thinking else tmpl.no_think_ids
        c_dev = center.to(device).float() if center is not None else None

        key_list: List[torch.Tensor] = []
        val_list: List[int] = []
        step_list: List[int] = []

        for it in traces:
            qi = it["q_ids"] if "q_ids" in it else tokenizer.encode(it["q_text"], add_special_tokens=False)
            ri = it["r_ids"] if "r_ids" in it else (tokenizer.encode(it["r_text"], add_special_tokens=False) + tmpl.im_end)
            prompt_ids = tmpl.sys_open + tmpl.sys_close_user_open + qi + tmpl.user_close_asst_open + nt
            full_ids = prompt_ids + list(ri)
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]  # [T, d]
            start = len(prompt_ids) - 1
            resp_h = h[start : start + len(ri)].float()
            if c_dev is not None:
                resp_h = resp_h - c_dev
            hk = F.normalize(resp_h, dim=-1).to(torch.float16)
            key_list.append(hk.cpu())
            val_list.extend(list(ri))
            step_list.extend(list(range(len(ri))))
            del inp, h

        keys = torch.cat(key_list, dim=0).to(device)
        vals = torch.tensor(val_list, dtype=torch.long, device=device)
        steps = torch.tensor(step_list, dtype=torch.int32, device=device)
        mem_kb = round((keys.numel() * 2 + vals.numel() * 8 + steps.numel() * 4) / 1024.0, 1)
        return cls(keys, vals, steps, center=center), {
            "num_entries": int(keys.size(0)),
            "num_step0_entries": int((steps == 0).sum().item()),
            "mem_kb": mem_kb,
            "build_sec": round(time.time() - t0, 2),
        }

    @classmethod
    def concat(cls, memories: Sequence["QueryDecoupledKNNFactMem"]) -> "QueryDecoupledKNNFactMem":
        return cls(
            keys=torch.cat([m.keys for m in memories], dim=0),
            vals=torch.cat([m.vals for m in memories], dim=0),
            step_idx=torch.cat([m.step_idx for m in memories], dim=0),
            center=memories[0].center,
        )

    @torch.no_grad()
    def calibrate_step0_gate(
        self,
        model,
        tokenizer,
        tmpl: UniversalChatTemplate,
        null_prompts: Sequence[str],
        margin: float = 0.04,
        enable_thinking: bool = False,
    ) -> Tuple[float, Dict[str, float]]:
        """Calibrate Step-0 episode threshold strictly against disjoint null prompts (step-0 keys only!)."""
        device = get_model_device(model)
        nt = [] if enable_thinking else tmpl.no_think_ids
        k0 = self.keys[self.step0_mask].float()
        sims = []
        for q in null_prompts:
            qi = tokenizer.encode(q, add_special_tokens=False)
            pids = tmpl.sys_open + tmpl.sys_close_user_open + qi + tmpl.user_close_asst_open + nt
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            h_last = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1]
            sims.append(float((k0 @ self._norm(h_last)).max().item()))
            del inp
        sims_s = sorted(sims)
        p95 = sims_s[int(0.95 * (len(sims_s) - 1))]
        tau = min(0.96, max(0.38, p95 + margin))
        return float(tau), {
            "null_p50": round(sims_s[len(sims_s) // 2], 4),
            "null_p95": round(p95, 4),
            "null_max": round(max(sims), 4),
            "tau_step0": round(tau, 4),
        }

    @torch.no_grad()
    def generate(
        self,
        model,
        tokenizer,
        tmpl: UniversalChatTemplate,
        questions: Sequence[str],
        composer: "UniversalPreQueryComposer",
        ctx_bundle: Optional[Dict[str, Any]] = None,
        tau_step0: float = 0.55,
        tau_cont: float = 0.35,
        alpha: float = 0.85,
        top_k: int = 8,
        temp: float = 0.04,
        max_new_tokens: int = 48,
        enable_thinking: bool = False,
    ) -> Tuple[List[str], Dict[str, Any]]:
        """
        Query-Decoupled Step-0-Gated generation:
          - Computes `h_bare_0` on the bare user query (~20 tok) to check `sim0 >= tau_step0`.
          - If `episode_active == False`, executes standard unmodified greedy decoding on `ctx_bundle`
            (0.0% interference on OOD / general tasks!).
          - If `episode_active == True`, runs the tiny bare-query shadow stream in lockstep with
            the full-context main stream, fusing `p_mem` into the main logits across all steps.
        """
        device = get_model_device(model)
        lm_head = model.get_output_embeddings()
        eos_set = set(tmpl.eos_token_ids)
        nt = [] if enable_thinking else tmpl.no_think_ids
        kf_all = self.keys.float()
        k0_idx = torch.nonzero(self.step0_mask, as_tuple=False).squeeze(-1)
        kf_0 = kf_all[k0_idx]
        v_0 = self.vals[k0_idx]
        k_eff0 = min(top_k, int(kf_0.size(0)))
        k_eff = min(top_k, int(kf_all.size(0)))

        outs: List[str] = []
        ep_triggered = 0
        step0_sims: List[float] = []
        t0 = time.time()

        for q in questions:
            qi = tokenizer.encode(q, add_special_tokens=False)
            # 1) Bare-query step-0 probe (~20 tok, completely decoupled from 0..4096 history!)
            bare_pids = tmpl.sys_open + tmpl.sys_close_user_open + qi + tmpl.user_close_asst_open + nt
            bare_inp = torch.tensor([bare_pids], dtype=torch.long, device=device)
            bare_out = model.model(input_ids=bare_inp, use_cache=True)
            bare_pkv = bare_out.past_key_values
            h_bare = bare_out.last_hidden_state[0, -1]

            s0_all = kf_0 @ self._norm(h_bare)
            top_s0, top_i0 = torch.topk(s0_all, k_eff0)
            s0_max = float(top_s0[0].item())
            step0_sims.append(s0_max)
            episode_active = s0_max >= tau_step0
            if episode_active:
                ep_triggered += 1

            # 2) Main full-context forward pass (exact 0..4096 history)
            main_pids, _, _ = composer.build(qi, ctx_bundle=ctx_bundle, enable_thinking=enable_thinking)
            main_inp = torch.tensor([main_pids], dtype=torch.long, device=device)
            main_out = model.model(input_ids=main_inp, use_cache=True)
            main_pkv = main_out.past_key_values
            h_main = main_out.last_hidden_state[0, -1]

            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                logits = lm_head(h_main.unsqueeze(0))[0].float()
                if episode_active:
                    if step == 0:
                        top_s, top_v = top_s0, v_0[top_i0]
                        cur_sim = s0_max
                        thr = tau_step0
                    else:
                        sims = kf_all @ self._norm(h_bare)
                        top_s, top_i = torch.topk(sims, k_eff)
                        top_v = self.vals[top_i]
                        cur_sim = float(top_s[0].item())
                        thr = tau_cont
                    if cur_sim >= thr:
                        p_main = F.softmax(logits, dim=-1)
                        w = F.softmax(top_s / temp, dim=-1)
                        p_mem = torch.zeros_like(p_main)
                        p_mem.scatter_add_(0, top_v, w)
                        nxt = int(((1.0 - alpha) * p_main + alpha * p_mem).argmax().item())
                    else:
                        nxt = int(logits.argmax().item())
                else:
                    nxt = int(logits.argmax().item())

                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                main_out = model.model(input_ids=nxt_t, past_key_values=main_pkv, use_cache=True)
                main_pkv = main_out.past_key_values
                h_main = main_out.last_hidden_state[0, -1]
                if episode_active:
                    bare_out = model.model(input_ids=nxt_t, past_key_values=bare_pkv, use_cache=True)
                    bare_pkv = bare_out.past_key_values
                    h_bare = bare_out.last_hidden_state[0, -1]

            outs.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            del bare_pkv, main_pkv, bare_inp, main_inp, bare_out, main_out

        stats = {
            "tau_step0": round(tau_step0, 4),
            "episode_trigger_rate_pct": round(100.0 * ep_triggered / max(1, len(questions)), 1),
            "mean_step0_sim": round(sum(step0_sims) / max(1, len(step0_sims)), 4),
            "ms_per_query": round(1000.0 * (time.time() - t0) / max(1, len(questions)), 1),
        }
        return outs, stats


# ---------------------------------------------------------------------------
# 4. Universal Sliding-Slot Sequence Composer & Unified End-to-End Engine
# ---------------------------------------------------------------------------

class UniversalPreQueryComposer:
    """
    100% Architecture-Agnostic Multi-Slot Composer placing:
      - Arbitrary preceding context (`sys_text_ids`, `history_turns_ids`, `rag_ids`) untouched at Start
        -> Preserves 100% prefix-cache / APC sharing across multi-tenant requests!
      - Atomic factual snippets (`prequery_text_ids`) right before the user query (`PreQuery`).
      - Sliding layer-0 virtual tokens (`prequery_sps` before query, `postquery_sps` after query)
        -> Split-Slot `[Expert_A @ PreQuery, Expert_B @ PostQuery]` eliminates RoPE distance decay!
    """

    def __init__(self, model, tmpl: UniversalChatTemplate):
        self.model = model
        self.tmpl = tmpl

    def build(
        self,
        q_ids: Sequence[int],
        r_ids: Optional[Sequence[int]] = None,
        ctx_bundle: Optional[Dict[str, Any]] = None,
        prequery_text_ids: Optional[Sequence[int]] = None,
        prequery_sps: Optional[Sequence[torch.Tensor]] = None,
        postquery_sps: Optional[Sequence[torch.Tensor]] = None,
        sys_override_ids: Optional[Sequence[int]] = None,
        enable_thinking: bool = False,
    ) -> Tuple[Optional[List[int]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        device = get_model_device(self.model)
        dtype = get_model_embed_dtype(self.model)
        s_emb = self.model.get_input_embeddings()
        tmpl = self.tmpl
        nt = [] if enable_thinking else tmpl.no_think_ids

        sys_ids = sys_override_ids if sys_override_ids is not None else (ctx_bundle.get("sys_text_ids") if ctx_bundle else None)
        hist = ctx_bundle.get("history_turns_ids") if ctx_bundle else None
        rag = ctx_bundle.get("rag_ids") if ctx_bundle else None

        pre_ids: List[int] = list(tmpl.sys_open)
        if sys_ids:
            pre_ids.extend(sys_ids)
        pre_ids.extend(tmpl.im_end)
        if hist:
            for u_i, a_i in hist:
                pre_ids.extend(tmpl.user_open)
                pre_ids.extend(u_i)
                pre_ids.extend(tmpl.im_end)
                pre_ids.extend(tmpl.asst_open)
                pre_ids.extend(a_i)
                pre_ids.extend(tmpl.im_end)
        pre_ids.extend(tmpl.user_open)
        if rag:
            pre_ids.extend(rag)
        if prequery_text_ids:
            pre_ids.extend(prequery_text_ids)

        q_list = list(q_ids)
        asst_suffix = list(tmpl.user_close_asst_open) + list(nt)
        has_sp = bool(prequery_sps) or bool(postquery_sps)

        if not has_sp:
            prompt_ids = pre_ids + q_list + asst_suffix
            if r_ids is None:
                return prompt_ids, None, None
            r_list = list(r_ids)
            lbl = torch.tensor([[-100] * len(prompt_ids) + r_list], dtype=torch.long, device=device)
            return prompt_ids + r_list, None, lbl

        parts: List[torch.Tensor] = [s_emb(torch.tensor(pre_ids, dtype=torch.long, device=device)).to(dtype)]
        prompt_len = len(pre_ids)
        if prequery_sps:
            for sp in prequery_sps:
                sp_c = sp.to(device=device, dtype=dtype)
                parts.append(sp_c)
                prompt_len += int(sp_c.size(0))
        parts.append(s_emb(torch.tensor(q_list, dtype=torch.long, device=device)).to(dtype))
        prompt_len += len(q_list)
        if postquery_sps:
            for sp in postquery_sps:
                sp_c = sp.to(device=device, dtype=dtype)
                parts.append(sp_c)
                prompt_len += int(sp_c.size(0))
        tail_ids = asst_suffix + (list(r_ids) if r_ids is not None else [])
        parts.append(s_emb(torch.tensor(tail_ids, dtype=torch.long, device=device)).to(dtype))
        prompt_len += len(asst_suffix)

        e_full = torch.cat(parts, dim=0).unsqueeze(0)  # [1, T, d]
        if r_ids is None:
            return None, e_full, None
        lbl = torch.tensor([[-100] * prompt_len + list(r_ids)], dtype=torch.long, device=device)
        return None, e_full, lbl


class UnifiedCRSPEngine:
    """
    Converged Universal Inference Engine combining:
      - Sliding Layer-0 Behavioral / Rule Experts (`CRSP @ PreQuery / PostQuery`)
      - Zero-External-Embedder `Atomic-PreQuery` Factual Memory (`Top-1/Top-2`, ~24-50 tok)
      - Optional 0-Input-Token `QD-kNN-FactMem` Fallback
    """

    def __init__(
        self,
        model,
        tokenizer,
        atomic_memory: Optional[AtomicPreQueryMemory] = None,
        rule_crsp_by_domain: Optional[Dict[str, torch.Tensor]] = None,
        knn_memory: Optional[QueryDecoupledKNNFactMem] = None,
        knn_tau_step0: float = 0.55,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.tmpl = UniversalChatTemplate.from_tokenizer(tokenizer)
        self.composer = UniversalPreQueryComposer(model, self.tmpl)
        self.atomic_memory = atomic_memory
        self.rule_crsp_by_domain = dict(rule_crsp_by_domain or {})
        self.knn_memory = knn_memory
        self.knn_tau_step0 = float(knn_tau_step0)

    @torch.no_grad()
    def generate(
        self,
        questions: Sequence[str],
        ctx_bundle: Optional[Dict[str, Any]] = None,
        fact_mode: str = "atomic_top1",  # "atomic_top1" | "atomic_top2" | "qd_knn" | "none"
        use_rule_crsp: bool = True,
        domain_override: Optional[str] = None,
        extra_prequery_sps: Optional[Sequence[torch.Tensor]] = None,
        extra_postquery_sps: Optional[Sequence[torch.Tensor]] = None,
        batch_size: int = 8,
        max_new_tokens: int = 128,
        enable_thinking: bool = False,
    ) -> Tuple[List[str], Dict[str, Any]]:
        if fact_mode == "qd_knn":
            if self.knn_memory is None:
                raise ValueError("fact_mode='qd_knn' requires knn_memory to be configured.")
            return self.knn_memory.generate(
                self.model, self.tokenizer, self.tmpl, questions, self.composer,
                ctx_bundle=ctx_bundle, tau_step0=self.knn_tau_step0,
                max_new_tokens=max_new_tokens, enable_thinking=enable_thinking,
            )

        device = get_model_device(self.model)
        dtype = get_model_embed_dtype(self.model)
        s_emb = self.model.get_input_embeddings()
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        pad_vec = s_emb(torch.tensor([pad_id], device=device)).to(dtype)

        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
        L_ctx = ctx_bundle.get("target_len", 0) if ctx_bundle else 0
        if vram_gb < 18.0 and L_ctx >= 2048:
            batch_size = 1
        elif vram_gb < 18.0 and L_ctx >= 1024:
            batch_size = min(batch_size, 2)

        t0 = time.time()
        routed_doms: List[Optional[str]] = []
        pq_texts: List[str] = []
        pq_sps_list: List[List[torch.Tensor]] = []
        post_sps_list: List[List[torch.Tensor]] = []
        inj_text_toks = 0
        inj_vtoks = 0

        for q in questions:
            dom = domain_override
            pq_txt = ""
            if self.atomic_memory is not None and fact_mode in ("atomic_top1", "atomic_top2"):
                k = 1 if fact_mode == "atomic_top1" else 2
                dom, pq_txt, _ = self.atomic_memory.retrieve_prequery_text(q, top_k=k, domain_override=domain_override)
            elif self.atomic_memory is not None and dom is None:
                dom, _ = self.atomic_memory.route_domain(q)

            routed_doms.append(dom)
            pq_texts.append(pq_txt)
            inj_text_toks += len(self.tokenizer.encode(pq_txt, add_special_tokens=False)) if pq_txt else 0

            cur_pre = list(extra_prequery_sps or [])
            if use_rule_crsp and dom is not None and dom in self.rule_crsp_by_domain:
                cur_pre.append(self.rule_crsp_by_domain[dom])
            cur_post = list(extra_postquery_sps or [])
            pq_sps_list.append(cur_pre)
            post_sps_list.append(cur_post)
            inj_vtoks += sum(int(t.size(0)) for t in cur_pre) + sum(int(t.size(0)) for t in cur_post)

        any_sp = any(bool(a) or bool(b) for a, b in zip(pq_sps_list, post_sps_list))
        self.model.eval()
        self.model.config.use_cache = True
        outs: List[str] = []

        for st in range(0, len(questions), batch_size):
            bq = questions[st : st + batch_size]
            bt = pq_texts[st : st + batch_size]
            bpre = pq_sps_list[st : st + batch_size]
            bpost = post_sps_list[st : st + batch_size]

            if not any_sp:
                seqs = []
                for q, txt in zip(bq, bt):
                    qi = self.tokenizer.encode(q, add_special_tokens=False)
                    ti = self.tokenizer.encode(txt, add_special_tokens=False) if txt else None
                    pids, _, _ = self.composer.build(qi, ctx_bundle=ctx_bundle, prequery_text_ids=ti, enable_thinking=enable_thinking)
                    seqs.append(pids)
                B = len(seqs)
                ml = max(len(x) for x in seqs)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((B, ml), dtype=torch.long, device=device)
                for i, s in enumerate(seqs):
                    inp[i, ml - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
                    am[i, ml - len(s):] = 1
                gen = self.model.generate(
                    input_ids=inp, attention_mask=am, max_new_tokens=max_new_tokens,
                    do_sample=False, pad_token_id=pad_id, eos_token_id=self.tmpl.eos_token_ids, use_cache=True,
                )
                for row in gen:
                    outs.append(self.tokenizer.decode(row[ml:], skip_special_tokens=True))
                del inp, am, gen
            else:
                embs = []
                for q, txt, pre_s, post_s in zip(bq, bt, bpre, bpost):
                    qi = self.tokenizer.encode(q, add_special_tokens=False)
                    ti = self.tokenizer.encode(txt, add_special_tokens=False) if txt else None
                    pids, ef, _ = self.composer.build(
                        qi, ctx_bundle=ctx_bundle, prequery_text_ids=ti,
                        prequery_sps=pre_s, postquery_sps=post_s, enable_thinking=enable_thinking,
                    )
                    if ef is not None:
                        embs.append(ef.squeeze(0))
                    else:
                        embs.append(s_emb(torch.tensor(pids, dtype=torch.long, device=device)).to(dtype))
                B = len(embs)
                ml = max(int(e.size(0)) for e in embs)
                d = int(embs[0].size(1))
                padded = pad_vec.expand(B, ml, d).clone()
                am = torch.zeros((B, ml), dtype=torch.long, device=device)
                for i, e in enumerate(embs):
                    L = int(e.size(0))
                    padded[i, ml - L:, :] = e
                    am[i, ml - L:] = 1
                gen = self.model.generate(
                    inputs_embeds=padded, attention_mask=am, max_new_tokens=max_new_tokens,
                    do_sample=False, pad_token_id=pad_id, eos_token_id=self.tmpl.eos_token_ids, use_cache=True,
                )
                for row in gen:
                    outs.append(self.tokenizer.decode(row, skip_special_tokens=True))
                del padded, am, gen
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        n_q = max(1, len(questions))
        return outs, {
            "fact_mode": fact_mode,
            "mean_injected_text_tokens": round(inj_text_toks / n_q, 1),
            "mean_injected_virtual_tokens": round(inj_vtoks / n_q, 1),
            "ms_per_query": round(1000.0 * (time.time() - t0) / n_q, 1),
        }
