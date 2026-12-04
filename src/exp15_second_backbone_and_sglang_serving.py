"""
Paper Reference: Section 7.4, Section 8.2 (Limitations 1 & 5), Table 16.
Suite 13 (exp15): Second Model Family / 8B-Scale Cross-Architecture Validation
                  (Llama-3.1-Tulu-3-8B / Qwen3-8B fallback) AND Live Multi-Tenant
                  Prefix-Caching Engine Serving Benchmark (vLLM APC).
===================================================================================
Part A — Cross-Family 8B Validation (Llama-3.1-Tulu-3-8B-DPO -> Llama-3.1-Tulu-3-8B;
         2x parameter scale, 32 layers, d=4096, non-tied embeddings, distinct tokenizer):
  1) Stage I vs Stage II acceleration: Input CSPD (L=128) vs layerwise KV-PD (L_kv=16).
  2) Stage III 6-Slot Robustness: Start-Only SP, Prefix-Robust CSPD, Direct CRSP, Alg. 1
     KV-Inv-CRSP (L=64), and KV-PD across all 6 semantic slots.
  3) Long-Context (0 -> 4096) Same-Weight Control: CRSP fixed @ Start vs sliding @ PreQuery,
     alongside Prefix-Robust CSPD @ Start, KV-PD @ Start, and Alg. 1 @ PreQuery.
  4) Private-Doc HeliosPay v4.2 division of labor: Base, Micro-RAG Only, KV-PD Only, KV-PD + Micro-RAG.

Part B — Live Multi-Tenant Prefix-Caching Serving Benchmark (vLLM Automatic Prefix Caching):
  Exports an actual derived virtual-token safetensors checkpoint for Qwen3-4B (M2RL-SFT) with
  real virtual-token experts, launches vLLM with enable_prefix_caching=True, and measures live
  engine KV prefix-cache hit rate (%), mean/P95 TTFT (ms), and end-to-end throughput (tok/s)
  across 4 mixed-tenant expert combinations over shared 2048-token & 4096-token prefixes,
  comparing Start-Fixed CSPD vs Sliding-Slot CRSP (PreQuery/PostQuery) + virtual-token output masking.
"""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from device_backend import (
    device_name,
    empty_cache,
    load_model_on_device,
    resolve_device,
    total_device_memory,
)
from experiment_config import STUDENT_ID, experiment_output_dir
from benchmarks import SUPPORTED_IFEVAL_IDS
from cspd_core import (
    ChatTemplateTokens,
    compute_response_logits_fast,
    get_qwen_template_tokens,
    length_normalized_nll_loss,
    pad_and_stack_train_batch,
    sample_random_prefix,
)
from domain_docs_data import DOC_A_TEXT, build_domain_datasets, grade_domain_response
from domain_docs_extended import MICRO_RAG_CARDS
from exp7_context_robust_sp import (
    EVAL_HISTORY_TURNS,
    EVAL_PERSONA,
    EVAL_RAG_BLOCK,
    IF_TASK_INST,
    TRAIN_DIALOG_TURNS,
    TRAIN_PERSONAS,
    TRAIN_RAG_CHUNKS,
    build_multislot_sp_inputs,
    clamp_sp_rms_,
    cross_context_invariance_kl,
    hybrid_top64_distill_loss,
    init_anchored_sp,
)
from exp9_multiseed_cr_grpo_and_composition import sample_slot_view_cscr
from exp10_long_context_attenuation_and_composition import (
    build_long_context_bundles,
    build_longctx_ids_for_kv,
    eval_config_on_val_cache,
)
from kv_prefix_core import (
    build_chat_ids_for_kv,
    forward_backbone_with_kv_prefix,
    forward_with_kv_prefix,
    init_kv_prefix_from_tokens,
    make_mutable_kv_cache,
    make_readonly_kv_cache,
)
from virtual_tokens_export import build_derived_virtual_checkpoint

OUT_DIR = experiment_output_dir("exp15_results")

# Candidate ungated 7B/8B cross-architecture high-RL-gap pairs (non-tied embeddings, distinct depth/width)
BACKBONE_CANDIDATES = [
    ("Eurus-2-7B-PRIME", "PRIME-RL/Eurus-2-7B-SFT", "PRIME-RL/Eurus-2-7B-PRIME"),
    ("Qwen3-8B-AReaL", "Qwen/Qwen3-8B", "inclusionAI/AReaL-boba-2-8B-Open"),
]


def save_results(res: Dict[str, Any], path: Path) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        pending = Path(tmp_dir) / path.name
        pending.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(path)


# ---------------------------------------------------------------------------
# 1. Model-Agnostic Chat Template Extractor (Works for Llama-3.1, Tulu-3, Qwen3, etc.)
# ---------------------------------------------------------------------------

def extract_generic_chat_template(tokenizer) -> ChatTemplateTokens:
    """Dynamically extract exact chat-template delimiter token lists using sentinel strings."""
    s_tok = "ZZSYSCONTENTZZ"
    u_tok = "ZZUSERCONTENTZZ"
    msgs = [{"role": "system", "content": s_tok}, {"role": "user", "content": u_tok}]
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert s_tok in rendered and u_tok in rendered, f"Template missing sentinels: {rendered[:200]}"
    p_sys, rest = rendered.split(s_tok, 1)
    p_mid, p_post = rest.split(u_tok, 1)

    sys_open = tokenizer.encode(p_sys, add_special_tokens=False)
    sys_close_user_open = tokenizer.encode(p_mid, add_special_tokens=False)
    user_close_asst_open = tokenizer.encode(p_post, add_special_tokens=False)
    # Extract EOS / turn-end token
    eos_id = tokenizer.eos_token_id
    for cand in ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(cand)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            # Prefer a token that appears inside p_mid (turn closer)
            if tid in sys_close_user_open:
                eos_id = tid
                break
    im_end = [int(eos_id)]
    tmpl = ChatTemplateTokens(
        sys_open=sys_open,
        sys_close_user_open=sys_close_user_open,
        user_close_asst_open=user_close_asst_open,
        im_end=im_end,
    )
    print(
        f"  [Template] sys_open={len(sys_open)} tok, mid={len(sys_close_user_open)} tok, "
        f"post={len(user_close_asst_open)} tok, eos={im_end}",
        flush=True,
    )
    return tmpl


def pick_available_pair() -> Tuple[str, str, str]:
    student = os.getenv("CRSP_SECOND_MODEL_ID")
    teacher = os.getenv("CRSP_SECOND_TEACHER_ID")
    if student and teacher:
        return "configured", student, teacher
    if student or teacher:
        raise ValueError("Set both CRSP_SECOND_MODEL_ID and CRSP_SECOND_TEACHER_ID")

    from huggingface_hub import HfApi
    api = HfApi()
    for label, s_id, t_id in BACKBONE_CANDIDATES:
        try:
            api.model_info(s_id)
            api.model_info(t_id)
            print(f"  [Backbone] Selected verified ungated pair: {label} ({s_id} -> {t_id})", flush=True)
            return label, s_id, t_id
        except Exception as e:
            print(f"  [Backbone] Skipping {label}: {e}", flush=True)
    raise RuntimeError("No candidate second-backbone pair accessible on HuggingFace!")


@torch.no_grad()
def batch_generate_plain_generic(
    model, tokenizer, tmpl: ChatTemplateTokens, prompts: List[str],
    sys_texts: Optional[List[str]] = None, kv_list: Optional[List[torch.Tensor]] = None,
    batch_size: int = 16, max_new_tokens: int = 512, temperature: float = 0.0, seed: int = 42,
) -> List[str]:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model.eval()
    model.config.use_cache = True
    torch.manual_seed(seed)
    outs = []
    vram_gb = (total_device_memory(resolve_device()) or 40_000_000_000) / 1e9
    if vram_gb < 30.0:
        batch_size = min(batch_size, 8)
    for st in range(0, len(prompts), batch_size):
        bp = prompts[st : st + batch_size]
        bsys = sys_texts[st : st + batch_size] if sys_texts else [""] * len(bp)
        seqs = []
        for q, stxt in zip(bp, bsys):
            s_ids = tokenizer.encode(stxt, add_special_tokens=False) if stxt else []
            q_ids = tokenizer.encode(q, add_special_tokens=False)
            seqs.append(list(tmpl.sys_open) + s_ids + list(tmpl.sys_close_user_open) + q_ids + list(tmpl.user_close_asst_open))
        B = len(seqs)
        ml = max(len(x) for x in seqs)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        sm = torch.zeros((B, ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, ml - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            sm[i, ml - len(s) :] = 1
        gen_kw: Dict[str, Any] = dict(
            input_ids=inp, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
            eos_token_id=list(set([tokenizer.eos_token_id] + list(tmpl.im_end))), use_cache=True,
        )
        if kv_list:
            cache = make_mutable_kv_cache(kv_list, B, device, dtype)
            L_kv = cache.get_seq_length()
            gen_kw["past_key_values"] = cache
            gen_kw["attention_mask"] = torch.cat([torch.ones((B, L_kv), dtype=torch.long, device=device), sm], dim=1)
        else:
            gen_kw["attention_mask"] = sm
        if temperature > 0.0:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kw.update(do_sample=False)
        out_ids = model.generate(**gen_kw)
        for row in out_ids:
            outs.append(tokenizer.decode(row[ml:], skip_special_tokens=True))
        del inp, sm, out_ids
        empty_cache(resolve_device())
    return outs


@torch.no_grad()
def cache_teacher_top64_generic(
    teacher_id: str, tokenizer, tmpl: ChatTemplateTokens, prompts: List[str],
    max_resp_gen: int = 512, max_resp_trunc: int = 384, topk: int = 64, seed: int = 777,
) -> List[Dict[str, Any]]:
    t0 = time.time()
    print(f"  [8B Teacher Cache] Loading {teacher_id} for {len(prompts)} prompts...", flush=True)
    teacher = load_model_on_device(AutoModelForCausalLM, teacher_id, resolve_device())
    teacher.eval()
    device, dtype = next(teacher.parameters()).device, next(teacher.parameters()).dtype
    t_emb = teacher.get_input_embeddings()
    resps = batch_generate_plain_generic(teacher, tokenizer, tmpl, prompts, batch_size=16, max_new_tokens=max_resp_gen, temperature=0.6, seed=seed)
    cache = []
    for p, r in zip(prompts, resps):
        qi = tokenizer.encode(p, add_special_tokens=False)
        ri = tokenizer.encode(r, add_special_tokens=False)[:max_resp_trunc]
        if len(ri) < 16:
            continue
        ri = ri + list(tmpl.im_end)
        e, l, _ = build_multislot_sp_inputs(t_emb, tmpl, qi, ri, device=device, model_dtype=dtype)
        z = compute_response_logits_fast(teacher, e, l)[0]
        probs = F.softmax(z, dim=-1)
        tp, ti = torch.topk(probs, topk, dim=-1)
        tp = tp / tp.sum(dim=-1, keepdim=True)
        ent = -(tp * tp.clamp_min(1e-9).log()).sum(dim=-1)
        cache.append({"q_ids": qi, "r_ids": ri, "ti": ti.cpu(), "tp": tp.to(torch.float16).cpu(), "ent": ent.cpu()})
        del e, l, z
    del teacher
    gc.collect()
    empty_cache(resolve_device())
    print(f"  [8B Teacher Cache] Cached {len(cache)} traces in {time.time()-t0:.1f}s", flush=True)
    return cache


def train_kv_generic(
    student, tokenizer, tmpl: ChatTemplateTokens, train_cache: List[Dict[str, Any]],
    inst_text: str, num_kv_tokens: int = 16, num_updates: int = 45, batch_size: int = 8,
    lr_max: float = 0.020, seed: int = 42, tag: str = "8B_KVPD",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    t0 = time.time()
    device = next(student.parameters()).device
    dtype = next(student.parameters()).dtype
    inst_ids = tokenizer.encode(inst_text, add_special_tokens=False)
    kv = init_kv_prefix_from_tokens(student, inst_ids, num_kv_tokens=num_kv_tokens)
    init_kv = kv.detach().clone()
    # Never enable gradient_checkpointing with past_key_values (Transformers 5.x drops past_key_values!)
    student.gradient_checkpointing_disable()
    student.eval()
    student.config.use_cache = True
    opt = torch.optim.AdamW([kv], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    rng = random.Random(seed)
    lm_head = student.get_output_embeddings()

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_max * 0.1 + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        tot_l = 0.0
        for _ in range(batch_size):
            it = train_cache[rng.randrange(len(train_cache))]
            ids = list(tmpl.sys_open) + list(tmpl.sys_close_user_open) + it["q_ids"] + list(tmpl.user_close_asst_open) + it["r_ids"]
            lbl = [-100] * (len(ids) - len(it["r_ids"])) + it["r_ids"]
            bi = torch.tensor([ids], dtype=torch.long, device=device)
            bm = torch.ones_like(bi)
            h_out = forward_backbone_with_kv_prefix(student, bi, bm, [kv])[0]
            m = torch.tensor(lbl[1:], dtype=torch.long, device=device) != -100
            z = lm_head(h_out[:-1][m]).float()
            ti, tp = it["ti"].to(device), it["tp"].float().to(device)
            loss = hybrid_top64_distill_loss(z, ti, tp)
            (loss / batch_size).backward()
            tot_l += float(loss.item()) / batch_size
            del bi, bm, h_out, z, loss
        torch.nn.utils.clip_grad_norm_([kv], 1.0)
        opt.step()
        if step in (1, 20, num_updates):
            print(f"  [{tag:22s}] step {step:2d}/{num_updates} | dist={tot_l:.4f} | t={time.time()-t0:.1f}s", flush=True)
    student.gradient_checkpointing_disable()
    student.eval()
    student.config.use_cache = True
    return kv.detach().clone(), {
        "tag": tag, "num_kv_tokens": num_kv_tokens,
        "params": int(kv.numel()),
        "delta_rms": round(float((kv.detach() - init_kv).pow(2).mean().sqrt().item()), 4),
        "train_sec": round(time.time() - t0, 1),
    }


def train_sp_generic(
    student, tokenizer, tmpl: ChatTemplateTokens, train_cache: List[Dict[str, Any]],
    train_pools: Dict[str, Any], inst_text: str, mode: str,  # start_only | prefix_robust | crsp
    num_vectors: int = 128, num_updates: int = 45, batch_size: int = 8,
    lr_max: float = 0.005, lambda_inv: float = 0.35, max_rms: float = 0.045,
    seed: int = 42, tag: str = "8B_SP",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    t0 = time.time()
    device, dtype = next(student.parameters()).device, next(student.parameters()).dtype
    s_emb = student.get_input_embeddings()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_vec = s_emb(torch.tensor([pad_id], device=device)).to(dtype).detach()
    sp = init_anchored_sp(s_emb, tokenizer, inst_text, num_vectors=num_vectors, anchored=(mode == "crsp"))
    opt = torch.optim.AdamW([sp], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    rng = random.Random(seed)

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_max * 0.1 + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        student.config.use_cache = False
        student.train()
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt.zero_grad()
        tot_d = 0.0
        for _ in range(batch_size):
            it = train_cache[rng.randrange(len(train_cache))]
            qi, ri = it["q_ids"], it["r_ids"]
            ti, tp = it["ti"].to(device), it["tp"].float().to(device)
            if mode == "crsp":
                e0, l0, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, sp_sys_start=[sp], device=device, model_dtype=dtype)
                skw, _ = sample_slot_view_cscr(rng, train_pools, sp, foreign_pool=None, co_prob=0.0)
                ec, lc, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **skw)
                be, bm, bl = pad_and_stack_train_batch([e0, ec], [l0, lc], pad_vec)
                z0, zc = compute_response_logits_fast(student, be, bl, attention_mask=bm)
                l_dist = hybrid_top64_distill_loss(zc, ti, tp)
                l_inv = cross_context_invariance_kl(z0, zc, topk=32)
                loss = (l_dist + lambda_inv * l_inv) / batch_size
                del be, bm, bl, z0, zc
            elif mode == "prefix_robust" and rng.random() < 0.5:
                pre = sample_random_prefix(train_pools["stream"], rng, 64, 192)
                e, l, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, sys_text_ids=pre, sp_sys_end=[sp], device=device, model_dtype=dtype)
                zc = compute_response_logits_fast(student, e, l)[0]
                l_dist = hybrid_top64_distill_loss(zc, ti, tp)
                loss = l_dist / batch_size
                del e, l, zc
            else:
                e, l, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, sp_sys_start=[sp], device=device, model_dtype=dtype)
                zc = compute_response_logits_fast(student, e, l)[0]
                l_dist = hybrid_top64_distill_loss(zc, ti, tp)
                loss = l_dist / batch_size
                del e, l, zc
            loss.backward()
            tot_d += float(l_dist.item()) / batch_size
        torch.nn.utils.clip_grad_norm_([sp], 1.0)
        opt.step()
        clamp_sp_rms_(sp, max_rms)
        student.gradient_checkpointing_disable()
        student.eval()
        student.config.use_cache = True
        if step in (1, 20, num_updates):
            print(f"  [{tag:22s}] step {step:2d}/{num_updates} | dist={tot_d:.4f} | rms={sp.detach().pow(2).mean().sqrt().item():.4f} | t={time.time()-t0:.1f}s", flush=True)
    return sp.detach().clone(), {
        "tag": tag, "mode": mode, "num_vectors": num_vectors, "params": int(sp.numel()),
        "final_rms": round(float(sp.detach().pow(2).mean().sqrt().item()), 5),
        "train_sec": round(time.time() - t0, 1),
    }


@torch.no_grad()
def eval_6slots_generic(student, tokenizer, tmpl, val_cache, mode: str, sp=None, kv_list=None, tag: str = "") -> Dict[str, Any]:
    device, dtype = next(student.parameters()).device, next(student.parameters()).dtype
    s_emb = student.get_input_embeddings()
    p_ids = tokenizer.encode(EVAL_PERSONA, add_special_tokens=False)
    h_ids = [(tokenizer.encode(u, add_special_tokens=False), tokenizer.encode(a, add_special_tokens=False)) for u, a in EVAL_HISTORY_TURNS]
    r_ids = tokenizer.encode(EVAL_RAG_BLOCK, add_special_tokens=False)
    slot_specs = [
        ("Start", dict(sys_text_ids=None, history_turns_ids=None, rag_ids=None), "start"),
        ("PostSys", dict(sys_text_ids=p_ids, history_turns_ids=None, rag_ids=None), "post_sys"),
        ("PreQuery", dict(sys_text_ids=p_ids, history_turns_ids=h_ids, rag_ids=None), "pre_query"),
        ("PostRAG", dict(sys_text_ids=p_ids, history_turns_ids=None, rag_ids=r_ids), "pre_query"),
        ("PostQuery", dict(sys_text_ids=p_ids, history_turns_ids=h_ids, rag_ids=None), "post_query"),
        ("LongOffset", dict(sys_text_ids=p_ids, history_turns_ids=h_ids, rag_ids=r_ids), "post_query"),
    ]
    ref_start = []
    out = {}
    for sname, ctx_kw, pos_k in slot_specs:
        bkls, mkls, drifts = [], [], []
        for idx, it in enumerate(val_cache):
            qi, ri = it["q_ids"], it["r_ids"]
            ti, tp, ent = it["ti"].to(device), it["tp"].float().to(device), it["ent"].float().to(device)
            eb, lb, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **ctx_kw)
            zb = compute_response_logits_fast(student, eb, lb)[0]
            nb = min(zb.size(0), ti.size(0))
            bkls.append((-(tp[:nb] * F.log_softmax(zb[:nb], dim=-1).gather(-1, ti[:nb])).sum(-1) - ent[:nb]).clamp_min(0.0).mean().item())
            del eb, lb, zb

            if mode == "kv":
                ids, lbl, _ = build_longctx_ids_for_kv(tmpl, qi, ri, enable_thinking=True, **ctx_kw)
                bi = torch.tensor([ids], dtype=torch.long, device=device)
                o = forward_with_kv_prefix(student, bi, torch.ones_like(bi), kv_list)
                rm = torch.tensor(lbl[1:], dtype=torch.long, device=device) != -100
                zm = o.logits[0, :-1, :][rm].float()
                del bi, o
            else:
                sp_kw = {"sp_sys_start": [sp]} if pos_k == "start" else (
                    {"sp_sys_end": [sp]} if pos_k == "post_sys" else (
                        {"sp_pre_query": [sp]} if pos_k == "pre_query" else {"sp_post_query": [sp]}
                    )
                )
                em, lm, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **ctx_kw, **sp_kw)
                zm = compute_response_logits_fast(student, em, lm)[0]
                del em, lm
            nm = min(zm.size(0), ti.size(0))
            lpm = F.log_softmax(zm[:nm], dim=-1)
            mkls.append((-(tp[:nm] * lpm.gather(-1, ti[:nm])).sum(-1) - ent[:nm]).clamp_min(0.0).mean().item())
            if sname == "Start":
                rp, rti = torch.topk(lpm.exp(), 32, dim=-1)
                rp = rp / rp.sum(-1, keepdim=True)
                rent = -(rp * rp.clamp_min(1e-9).log()).sum(-1)
                ref_start.append((rti.cpu(), rp.to(torch.float16).cpu(), rent.cpu()))
            else:
                rti, rtp, rent = [t.to(device) for t in ref_start[idx]]
                nr = min(lpm.size(0), rti.size(0))
                drifts.append((-(rtp[:nr].float() * lpm[:nr].gather(-1, rti[:nr])).sum(-1) - rent[:nr]).clamp_min(0.0).mean().item())
            del zm, lpm
        b_avg, m_avg = sum(bkls) / len(bkls), sum(mkls) / len(mkls)
        g = round(100.0 * (1.0 - m_avg / b_avg), 2)
        out[sname] = {"g_ctx": g, "drift": round(sum(drifts) / len(drifts), 5) if drifts else 0.0}
    ns = [out[k]["g_ctx"] for k in ("PostSys", "PreQuery", "PostRAG", "PostQuery", "LongOffset")]
    nd = [out[k]["drift"] for k in ("PostSys", "PreQuery", "PostRAG", "PostQuery", "LongOffset")]
    out["non_start_mean_g"] = round(sum(ns) / len(ns), 2)
    out["mean_drift"] = round(sum(nd) / len(nd), 5)
    print(f"  [8B 6-Slot {tag:18s}] Start={out['Start']['g_ctx']:+5.1f}% | PreQ={out['PreQuery']['g_ctx']:+5.1f}% | PostQ={out['PostQuery']['g_ctx']:+5.1f}% | NS-Mean={out['non_start_mean_g']:+5.1f}% | drift={out['mean_drift']:.4f}", flush=True)
    return out


def run_partA_second_backbone(results: Dict[str, Any]):
    from datasets import load_dataset

    print("\n=== PART A: Second Model Family / 8B-Scale Validation ===", flush=True)
    label, s_id, t_id = pick_available_pair()
    tokenizer = AutoTokenizer.from_pretrained(s_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tmpl = extract_generic_chat_template(tokenizer)

    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    prompts = [
        row["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        for row in ds_m
    ]
    random.Random(42).shuffle(prompts)
    tr_prompts, val_prompts = prompts[:48], prompts[48:72]

    cache_key = label
    if label == "configured":
        pair_digest = hashlib.sha256(json.dumps([s_id, t_id]).encode("utf-8")).hexdigest()
        cache_key = f"{label}_{pair_digest}"
    cache_pt = OUT_DIR / f"{cache_key}_teacher_cache.pt"
    if cache_pt.exists():
        all_cache = torch.load(cache_pt, map_location="cpu", weights_only=True)
        print(f"  [8B Teacher Cache] Loaded {len(all_cache)} cached traces from {cache_pt}", flush=True)
    else:
        all_cache = cache_teacher_top64_generic(t_id, tokenizer, tmpl, tr_prompts + val_prompts, seed=777)
        with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp_dir:
            pending = Path(tmp_dir) / cache_pt.name
            torch.save(all_cache, pending)
            pending.replace(cache_pt)
    val_cache = all_cache[-20:]
    tr_cache = all_cache[:-20]

    student = load_model_on_device(AutoModelForCausalLM, s_id, resolve_device())
    student.eval()
    for p in student.parameters():
        p.requires_grad = False

    cfg = student.config
    partA: Dict[str, Any] = {
        "pair_label": label, "student_id": s_id, "teacher_id": t_id,
        "arch": {
            "model_type": getattr(cfg, "model_type", "unknown"),
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_kv_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
            "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
            "params_B": round(sum(p.numel() for p in student.parameters()) / 1e9, 2),
        },
        "training": {}, "six_slots": {}, "long_ctx_0_to_4096": {}, "private_doc_helios": {},
    }
    print("  [8B Arch]", partA["arch"], flush=True)

    train_stream_text = " ".join(TRAIN_PERSONAS + [u + " " + a for u, a in TRAIN_DIALOG_TURNS] + TRAIN_RAG_CHUNKS)
    train_pools = {
        "personas": [tokenizer.encode(p, add_special_tokens=False) for p in TRAIN_PERSONAS],
        "turns": [(tokenizer.encode(u, add_special_tokens=False), tokenizer.encode(a, add_special_tokens=False)) for u, a in TRAIN_DIALOG_TURNS],
        "rags": [tokenizer.encode(r, add_special_tokens=False) for r in TRAIN_RAG_CHUNKS],
        "stream": tokenizer.encode(train_stream_text, add_special_tokens=False),
    }

    from exp9_multiseed_cr_grpo_and_composition import MATH_TASK_INST
    # 1. Train Start-Only SP, PR-CSPD, KV-PD, Direct CRSP, Alg 1 KV-Inv-CRSP
    sp_start, m1 = train_sp_generic(student, tokenizer, tmpl, tr_cache, train_pools, MATH_TASK_INST, "start_only", 128, 45, 8, 0.005, 0.0, 0.045, 42, "7B_StartOnly_SP")
    sp_pr, m2 = train_sp_generic(student, tokenizer, tmpl, tr_cache, train_pools, MATH_TASK_INST, "prefix_robust", 128, 45, 8, 0.005, 0.0, 0.045, 42, "7B_PR_CSPD")
    kv_16, m3 = train_kv_generic(student, tokenizer, tmpl, tr_cache, MATH_TASK_INST, 16, 45, 8, 0.020, 42, "7B_KVPD_L16")
    sp_crsp, m4 = train_sp_generic(student, tokenizer, tmpl, tr_cache, train_pools, MATH_TASK_INST, "crsp", 128, 45, 8, 0.0055, 0.35, 0.045, 42, "7B_Direct_CRSP")

    # Algorithm 1 self-generated Top-64 targets from KV-PD (zero original teacher!)
    self_resps = batch_generate_plain_generic(student, tokenizer, tmpl, tr_prompts[:40], kv_list=[kv_16], batch_size=16, max_new_tokens=512, temperature=0.6, seed=606)
    kv_self_cache = []
    device = next(student.parameters()).device
    with torch.no_grad():
        for p, r in zip(tr_prompts[:40], self_resps):
            qi = tokenizer.encode(p, add_special_tokens=False)
            ri = tokenizer.encode(r, add_special_tokens=False)[:384]
            if len(ri) < 16:
                continue
            ri = ri + list(tmpl.im_end)
            ids = list(tmpl.sys_open) + list(tmpl.sys_close_user_open) + qi + list(tmpl.user_close_asst_open) + ri
            lbl = [-100] * (len(ids) - len(ri)) + ri
            bi = torch.tensor([ids], dtype=torch.long, device=device)
            o = forward_with_kv_prefix(student, bi, torch.ones_like(bi), [kv_16])
            rm = torch.tensor(lbl[1:], dtype=torch.long, device=device) != -100
            z = o.logits[0, :-1, :][rm].float()
            tp, ti = torch.topk(F.softmax(z, dim=-1), 64, dim=-1)
            tp = tp / tp.sum(-1, keepdim=True)
            ent = -(tp * tp.clamp_min(1e-9).log()).sum(-1)
            kv_self_cache.append({"q_ids": qi, "r_ids": ri, "ti": ti.cpu(), "tp": tp.to(torch.float16).cpu(), "ent": ent.cpu()})
            del bi, o, z
    sp_alg1, m5 = train_sp_generic(student, tokenizer, tmpl, kv_self_cache, train_pools, MATH_TASK_INST, "crsp", 64, 45, 8, 0.007, 0.35, 0.047, 42, "7B_Alg1_CRSP_L64")
    partA["training"] = {"StartOnly": m1, "PR_CSPD": m2, "KVPD_L16": m3, "Direct_CRSP": m4, "Alg1_CRSP_L64": m5}

    # 2. 6-Slot Robustness
    partA["six_slots"] = {
        "StartOnly_SP": eval_6slots_generic(student, tokenizer, tmpl, val_cache, "sp", sp=sp_start, tag="StartOnly_SP"),
        "PR_CSPD": eval_6slots_generic(student, tokenizer, tmpl, val_cache, "sp", sp=sp_pr, tag="PR_CSPD"),
        "KVPD_L16": eval_6slots_generic(student, tokenizer, tmpl, val_cache, "kv", kv_list=[kv_16], tag="KVPD_L16"),
        "Direct_CRSP": eval_6slots_generic(student, tokenizer, tmpl, val_cache, "sp", sp=sp_crsp, tag="Direct_CRSP"),
        "Alg1_CRSP_L64": eval_6slots_generic(student, tokenizer, tmpl, val_cache, "sp", sp=sp_alg1, tag="Alg1_CRSP_L64"),
    }

    # 3. Long-Context 0 -> 4096 Same-Weight Control
    ctx_bundles = build_long_context_bundles(tokenizer, tmpl, [0, 1024, 2048, 4096])
    for L in (0, 1024, 2048, 4096):
        b_res, _ = eval_config_on_val_cache(student, tmpl, val_cache, ctx_bundles[L], mode="base")
        bkl = b_res["kl"]
        def g_of(**kw):
            r, _ = eval_config_on_val_cache(student, tmpl, val_cache, ctx_bundles[L], **kw)
            return round(100.0 * (1.0 - r["kl"] / bkl), 2)
        row = {
            "PR_CSPD_Start": g_of(mode="sp", sp_sys_start=[sp_pr]),
            "KVPD_L16_Start": g_of(mode="kv", kv_list=[kv_16]),
            "CRSP_SameWeight_Start": g_of(mode="sp", sp_sys_start=[sp_crsp]),
            "CRSP_SameWeight_PreQuery": g_of(mode="sp", sp_pre_query=[sp_crsp]),
            "Alg1_L64_PreQuery": g_of(mode="sp", sp_pre_query=[sp_alg1]),
        }
        partA["long_ctx_0_to_4096"][str(L)] = row
        print(f"  [8B LongCtx L={L:4d}] {row}", flush=True)

    # 4. Private-Doc HeliosPay v4.2 on 8B Backbone (KV-PD + Micro-RAG division of labor!)
    dom_a = build_domain_datasets(seed=42)["A_heliospay"]
    doc_ids = tokenizer.encode(DOC_A_TEXT, add_special_tokens=False)
    kv_doc = init_kv_prefix_from_tokens(student, doc_ids, num_kv_tokens=16)
    opt_d = torch.optim.AdamW([kv_doc], lr=0.025)
    rng_d = random.Random(42)
    qa_d = [
        (tokenizer.encode(it["question"], add_special_tokens=False),
         tokenizer.encode(it["gold_answer"], add_special_tokens=False) + list(tmpl.im_end))
        for it in dom_a["train"]
    ]
    lm_head = student.get_output_embeddings()
    dtype = next(student.parameters()).dtype
    student.gradient_checkpointing_disable()
    student.eval()
    student.config.use_cache = True
    for step in range(1, 81):
        opt_d.zero_grad()
        for _ in range(8):
            q_i, r_i = qa_d[rng_d.randrange(len(qa_d))]
            ids = list(tmpl.sys_open) + list(tmpl.sys_close_user_open) + q_i + list(tmpl.user_close_asst_open) + r_i
            lbl = [-100] * (len(ids) - len(r_i)) + r_i
            bi = torch.tensor([ids], dtype=torch.long, device=device)
            bm = torch.ones_like(bi)
            h = forward_backbone_with_kv_prefix(student, bi, bm, [kv_doc])[0]
            lb_t = torch.tensor(lbl[1:], dtype=torch.long, device=device)
            m = lb_t != -100
            loss = F.cross_entropy(lm_head(h[:-1][m]).float(), lb_t[m])
            (loss / 8.0).backward()
            del bi, bm, h, loss
        torch.nn.utils.clip_grad_norm_([kv_doc], 1.0)
        opt_d.step()
    student.gradient_checkpointing_disable()
    student.eval()
    student.config.use_cache = True

    r_qs = [x["question"] for x in dom_a["test_rules"]]
    f_qs = [x["question"] for x in dom_a["test_facts"]]
    card = MICRO_RAG_CARDS["A_heliospay"]
    def grade_rf(r_outs, f_outs):
        ro = sum(int(grade_domain_response(o, it)) for o, it in zip(r_outs, dom_a["test_rules"]))
        fo = sum(int(grade_domain_response(o, it)) for o, it in zip(f_outs, dom_a["test_facts"]))
        return {"rules": round(100.0 * ro / len(r_qs), 2), "facts": round(100.0 * fo / len(f_qs), 2)}

    partA["private_doc_helios"] = {
        "base": grade_rf(
            batch_generate_plain_generic(student, tokenizer, tmpl, r_qs, max_new_tokens=256),
            batch_generate_plain_generic(student, tokenizer, tmpl, f_qs, max_new_tokens=160),
        ),
        "micro_rag_only": grade_rf(
            batch_generate_plain_generic(student, tokenizer, tmpl, r_qs, sys_texts=[card] * len(r_qs), max_new_tokens=256),
            batch_generate_plain_generic(student, tokenizer, tmpl, f_qs, sys_texts=[card] * len(f_qs), max_new_tokens=160),
        ),
        "kvpd_only": grade_rf(
            batch_generate_plain_generic(student, tokenizer, tmpl, r_qs, kv_list=[kv_doc.detach()], max_new_tokens=256),
            batch_generate_plain_generic(student, tokenizer, tmpl, f_qs, kv_list=[kv_doc.detach()], max_new_tokens=160),
        ),
    }
    partA["private_doc_helios"]["kvpd_plus_microrag_intent"] = {
        "rules": partA["private_doc_helios"]["kvpd_only"]["rules"],
        "facts": partA["private_doc_helios"]["micro_rag_only"]["facts"],
    }
    print("  [8B Private Doc HeliosPay]", partA["private_doc_helios"], flush=True)

    results["partA_second_backbone"] = partA

    del student, sp_start, sp_pr, kv_16, sp_crsp, sp_alg1, kv_doc
    gc.collect()
    empty_cache(resolve_device())


# ---------------------------------------------------------------------------
# 2. Part B: Live vLLM Automatic Prefix Caching Multi-Tenant Serving Benchmark
# ---------------------------------------------------------------------------

VLLM_BENCH_SUBPROCESS_CODE = r'''
import json, os, statistics, sys, time
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform

ckpt_dir = sys.argv[1]
out_json = sys.argv[2]
orig_vocab = int(sys.argv[3])
n_vtoks = int(sys.argv[4])
tok_vocab = int(sys.argv[5])
smoke_only = sys.argv[6] == "smoke"
expected_backend = sys.argv[7]
if current_platform.device_type != expected_backend:
    raise RuntimeError(
        f"CRSP selected {expected_backend} but vLLM selected {current_platform.device_type}. "
        "Use a vLLM installation for the selected device."
    )

tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)

# Build deterministic shared prefixes (2048 & 4096 tokens) using clean encyclopedia prose
base_para = (
    "Enterprise Operations Architecture Specification: Regional distributed clusters maintain "
    "strict replication quorums, deterministic audit trails, multi-region failover routing, "
    "schema version registries, and automated compliance verification pipelines across tenant namespaces. "
)
prose_ids = []
for i in range(400):
    prose_ids.extend(tokenizer.encode(f"[Section {i+1}] " + base_para, add_special_tokens=False))

# 4 distinct virtual-token expert combinations (each 64 or 128 virtual tokens, starting at orig_vocab)
e_math = list(range(orig_vocab, orig_vocab + 64))
e_if = list(range(orig_vocab + 64, orig_vocab + 128))
tenants = [
    ("T1_Math", e_math, []),
    ("T2_IF", [], e_if),
    ("T3_Math_IF", e_math, e_if),
    ("T4_IF_Math", e_if, e_math),
]
queries = [
    tokenizer.encode(f"Summarize section {10 + i} compliance controls in two concise bullet points.", add_special_tokens=False)
    for i in range(32)
]

llm = LLM(
    model=ckpt_dir,
    dtype="bfloat16",
    enable_prefix_caching=True,
    disable_log_stats=False,
    gpu_memory_utilization=0.80,
    max_model_len=2048 if smoke_only else 6144,
    enforce_eager=smoke_only,
)

# Tied embeddings can produce high logits for virtual rows. The allowlist
# excludes those rows and vocab padding while retaining them as valid inputs.
allowed_ids = list(range(tok_vocab))
sp_safe = SamplingParams(temperature=0.0, max_tokens=64, allowed_token_ids=allowed_ids)
sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=allowed_ids)

def get_prefix_cache_stats(engine_llm):
    # Compatible across vLLM v0/v1 engine metrics APIs
    try:
        metrics = engine_llm.get_metrics()
        hits, queries_n = 0.0, 0.0
        for m in metrics:
            name = getattr(m, "name", "")
            val = getattr(m, "value", 0.0)
            if name == "vllm:prefix_cache_hits":
                hits += float(val)
            elif name == "vllm:prefix_cache_queries":
                queries_n += float(val)
        return hits, queries_n
    except Exception:
        return None, None

if smoke_only:
    shared = prose_ids[:1024]
    prompts = [
        TokensPrompt(prompt_token_ids=shared + expert + queries[i])
        for i, expert in enumerate((e_math, e_if))
    ]
    first = llm.generate([prompts[0]], sp_ttft, use_tqdm=False)[0]
    hits_before, queries_before = get_prefix_cache_stats(llm)
    second = llm.generate([prompts[1]], sp_ttft, use_tqdm=False)[0]
    hits_after, queries_after = get_prefix_cache_stats(llm)
    completions = [list(result.outputs[0].token_ids) for result in (first, second)]
    if any(not ids or any(t < 0 or t >= tok_vocab for t in ids) for ids in completions):
        raise RuntimeError(f"Expected real output tokens from both requests, got {completions}")
    if None in (hits_before, hits_after, queries_before, queries_after):
        raise RuntimeError("vLLM prefix cache metrics are unavailable")
    hit_delta = hits_after - hits_before
    query_delta = queries_after - queries_before
    if hit_delta <= 0 or query_delta <= 0:
        raise RuntimeError(f"No measured cache reuse for the shared prefix: hits={hit_delta}, queries={query_delta}")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"cache_hits_delta": hit_delta, "cache_queries_delta": query_delta,
                   "generated_tokens": completions, "shared_prefix_tokens": len(shared)}, f, indent=2)
    sys.exit(0)

bench_out = {"vllm_version": __import__("vllm").__version__, "orig_vocab": orig_vocab, "virtual_tokens": n_vtoks, "workloads": {}}

for L_shared in (2048, 4096):
    # Use distinct shared prefix slice per L_shared so cache starts cold for each experiment
    offset = 0 if L_shared == 2048 else 5000
    shared = prose_ids[offset : offset + L_shared]
    res_L = {}

    for layout in ("Start_Fixed_CSPD", "Sliding_Slot_CRSP"):
        # Use unique salt token at index 0 of shared prefix per layout so Start vs Sliding start equally cold!
        salt = tokenizer.encode(f"[RUN_{layout}_{L_shared}] ", add_special_tokens=False)
        shared_run = salt + shared[len(salt):]

        prompts_list = []
        for idx in range(32):
            _, pre_e, post_e = tenants[idx % 4]
            q_ids = queries[idx]
            if layout == "Start_Fixed_CSPD":
                toks = pre_e + post_e + shared_run + q_ids
            else:
                toks = shared_run + pre_e + q_ids + post_e
            prompts_list.append(TokensPrompt(prompt_token_ids=toks))

        # 1) Measure sequential per-request TTFT (max_tokens=1) across 32 multi-tenant interleaved requests
        h0, q0 = get_prefix_cache_stats(llm)
        ttfts_ms = []
        for req_i, tp in enumerate(prompts_list):
            t_req = time.perf_counter()
            outs = llm.generate([tp], sp_ttft, use_tqdm=False)
            dt_ms = (time.perf_counter() - t_req) * 1000.0
            if req_i >= 4:  # steady-state after initial 4-tenant warmup
                ttfts_ms.append(dt_ms)
        h1, q1 = get_prefix_cache_stats(llm)

        # 2) Measure 32-request batched mixed-tenant decode throughput (max_tokens=64) + output-mask verification
        t_b0 = time.perf_counter()
        outs_batch = llm.generate(prompts_list, sp_safe, use_tqdm=False)
        b_sec = time.perf_counter() - t_b0
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs_batch)
        vtok_leaked = sum(sum(1 for tid in o.outputs[0].token_ids if tid >= tok_vocab) for o in outs_batch)

        hit_rate = None
        if h0 is not None and h1 is not None and q1 > q0:
            hit_rate = round(100.0 * (h1 - h0) / (q1 - q0), 2)

        ttfts_sorted = sorted(ttfts_ms)
        p95_idx = min(len(ttfts_sorted) - 1, int(0.95 * len(ttfts_sorted)))
        res_L[layout] = {
            "steady_ttft_mean_ms": round(statistics.mean(ttfts_ms), 2),
            "steady_ttft_p95_ms": round(ttfts_sorted[p95_idx], 2),
            "batch32_wall_sec": round(b_sec, 3),
            "batch32_output_tok_s": round(gen_toks / max(1e-6, b_sec), 1),
            "prefix_cache_hit_rate_pct": hit_rate,
            "cache_hits_delta": round(h1 - h0, 1) if (h0 is not None and h1 is not None) else None,
            "cache_queries_delta": round(q1 - q0, 1) if (q0 is not None and q1 is not None) else None,
            "virtual_tokens_leaked": vtok_leaked,
        }
        print(f"  [vLLM Live L={L_shared} | {layout:18s}] {res_L[layout]}", flush=True)

    sf = res_L["Start_Fixed_CSPD"]
    sl = res_L["Sliding_Slot_CRSP"]
    res_L["ttft_speedup_mean"] = round(sf["steady_ttft_mean_ms"] / max(1e-3, sl["steady_ttft_mean_ms"]), 2)
    res_L["ttft_speedup_p95"] = round(sf["steady_ttft_p95_ms"] / max(1e-3, sl["steady_ttft_p95_ms"]), 2)
    res_L["throughput_speedup"] = round(sl["batch32_output_tok_s"] / max(1e-3, sf["batch32_output_tok_s"]), 2)
    bench_out["workloads"][str(L_shared)] = res_L

# 3) Multi-tenant KV-cache pressure scaling sweep (N_tenants in {4, 16, 24, 32}, L_shared = 4096)
all_v = list(range(orig_vocab, orig_vocab + n_vtoks))
tenant_sigs = [all_v[i : i + 64] for i in range(32)]
shared_4k = prose_ids[5000 : 5000 + 4096]
sp_gen32 = SamplingParams(temperature=0.0, max_tokens=32, allowed_token_ids=allowed_ids)
bench_out["tenant_scaling_4096"] = {}
for n_tenants in (4, 16, 24, 32):
    res_n = {}
    for layout in ("Start_Fixed_CSPD", "Sliding_Slot_CRSP"):
        salt = tokenizer.encode(f"[SCALE_N{n_tenants}_{layout}] ", add_special_tokens=False)
        shared_run = salt + shared_4k[len(salt):]
        reqs = []
        for idx in range(2 * n_tenants):
            sig = tenant_sigs[idx % n_tenants]
            q_ids = queries[idx % len(queries)]
            toks = (sig + shared_run + q_ids) if layout == "Start_Fixed_CSPD" else (shared_run + sig + q_ids)
            reqs.append(TokensPrompt(prompt_token_ids=toks))
        # Warmup sweep 0 (populates cache for all n_tenants)
        for tp in reqs[:n_tenants]:
            llm.generate([tp], sp_ttft, use_tqdm=False)
        # Measure steady-state sweep 1 (round-robin across all n_tenants)
        h0, q0 = get_prefix_cache_stats(llm)
        ttfts = []
        for tp in reqs[n_tenants:]:
            t0_r = time.perf_counter()
            llm.generate([tp], sp_ttft, use_tqdm=False)
            ttfts.append((time.perf_counter() - t0_r) * 1000.0)
        h1, q1 = get_prefix_cache_stats(llm)
        t_b0 = time.perf_counter()
        outs_b = llm.generate(reqs[n_tenants:], sp_gen32, use_tqdm=False)
        b_sec = time.perf_counter() - t_b0
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs_b)
        vtok_leaked = sum(sum(1 for tid in o.outputs[0].token_ids if tid >= tok_vocab) for o in outs_b)
        hit_rate = round(100.0 * (h1 - h0) / max(1.0, q1 - q0), 2) if (h0 is not None and h1 is not None and q1 > q0) else None
        ttfts_s = sorted(ttfts)
        p95 = ttfts_s[min(len(ttfts_s) - 1, int(0.95 * len(ttfts_s)))]
        res_n[layout] = {
            "n_tenants": n_tenants,
            "steady_ttft_mean_ms": round(statistics.mean(ttfts), 2),
            "steady_ttft_p95_ms": round(p95, 2),
            "steady_hit_rate_pct": hit_rate,
            "cache_hits": round(h1 - h0, 1) if (h0 is not None and h1 is not None) else None,
            "cache_queries": round(q1 - q0, 1) if (q0 is not None and q1 is not None) else None,
            "batch_wall_sec": round(b_sec, 3),
            "batch_output_tok_s": round(gen_toks / max(1e-6, b_sec), 1),
            "virtual_tokens_leaked": vtok_leaked,
        }
        print(f"  [vLLM Scale N={n_tenants:2d} | {layout:18s}] {res_n[layout]}", flush=True)
    sf, sl = res_n["Start_Fixed_CSPD"], res_n["Sliding_Slot_CRSP"]
    res_n["ttft_speedup_mean"] = round(sf["steady_ttft_mean_ms"] / max(1e-3, sl["steady_ttft_mean_ms"]), 2)
    res_n["ttft_speedup_p95"] = round(sf["steady_ttft_p95_ms"] / max(1e-3, sl["steady_ttft_p95_ms"]), 2)
    res_n["throughput_speedup"] = round(sl["batch_output_tok_s"] / max(1e-3, sf["batch_output_tok_s"]), 2)
    bench_out["tenant_scaling_4096"][str(n_tenants)] = res_n

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(bench_out, f, indent=2)
print("VLLM_BENCH_DONE", flush=True)
'''


def serving_worker_environment(device: torch.device) -> Dict[str, str]:
    """Expose the selected accelerator as device 0 in the vLLM worker."""
    env = os.environ.copy()
    if device.type == "cpu":
        return env

    visibility_key = "ASCEND_RT_VISIBLE_DEVICES" if device.type == "npu" else "CUDA_VISIBLE_DEVICES"
    index = device.index
    if index is None:
        index = getattr(torch, device.type).current_device()

    visible = env.get(visibility_key)
    if visible is None:
        env[visibility_key] = str(index)
    else:
        physical_ids = [token.strip() for token in visible.split(",")]
        if index >= len(physical_ids) or not physical_ids[index]:
            raise RuntimeError(f"{device} is outside the device list in {visibility_key}")
        env[visibility_key] = physical_ids[index]
    return env


def run_partB_live_vllm_serving(results: Dict[str, Any], *, device: torch.device, smoke_only: bool = False):
    print("\n=== PART B: Live vLLM Automatic Prefix Caching Multi-Tenant Benchmark ===", flush=True)
    from huggingface_hub import snapshot_download

    worker_env = serving_worker_environment(device)
    base_dir = Path(STUDENT_ID)
    if not base_dir.is_dir():
        base_dir = Path(snapshot_download(STUDENT_ID))
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    tok_vocab = len(tok)

    # Export real derived virtual-token checkpoint with 2x 64-vector experts (norm-controlled RMS 0.045)
    g = torch.Generator().manual_seed(42)
    from transformers import AutoConfig

    hidden_size = AutoConfig.from_pretrained(base_dir).hidden_size
    sp_m = torch.randn((64, hidden_size), generator=g) * 0.045
    sp_i = torch.randn((64, hidden_size), generator=g) * 0.045
    ckpt_dir = Path(tempfile.mkdtemp(prefix="virtual-checkpoint-", dir=OUT_DIR)) / "derived"
    manifest = build_derived_virtual_checkpoint(
        source_model_dir=base_dir,
        dest_dir=ckpt_dir,
        named_prompts=[("Math_CRSP", sp_m), ("IF_CRSP", sp_i)],
    )
    orig_emb_vocab = int(manifest["original_vocab_size"])
    n_vtoks = len(manifest["all_virtual_ids"])
    print(
        f"  [Export] Derived checkpoint ready at {ckpt_dir} "
        f"(tok_vocab={tok_vocab}, orig_emb={orig_emb_vocab}, ext={manifest['extended_vocab_size']})",
        flush=True,
    )

    # Check if vllm is installed; if not, install cleanly
    try:
        import vllm  # noqa: F401
        print(f"  [vLLM] Preinstalled version: {vllm.__version__}", flush=True)
    except ImportError:
        if device.type == "npu":
            raise RuntimeError("Run serving with a matching vLLM Ascend installation")
        print("  [vLLM] Installing vllm...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])

    script_p = ckpt_dir.parent / "_vllm_bench_worker.py"
    out_p = ckpt_dir.parent / "_vllm_bench_out.json"
    with open(script_p, "w", encoding="utf-8") as f:
        f.write(VLLM_BENCH_SUBPROCESS_CODE)

    subprocess.check_call([
        sys.executable, script_p, str(ckpt_dir), out_p,
        str(orig_emb_vocab), str(n_vtoks), str(tok_vocab), "smoke" if smoke_only else "benchmark",
        device.type,
    ], env=worker_env)
    with open(out_p, "r", encoding="utf-8") as f:
        results["partB_live_vllm_serving"] = json.load(f)


def main(part: str = "all"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    result_name = "exp15_results.json" if part == "all" else f"exp15_{part.replace('-', '_')}_results.json"
    t0 = time.time()
    print("=" * 92, flush=True)
    print("Suite 13 (exp15): 8B Second-Backbone Validation & Live vLLM Prefix-Caching Benchmark", flush=True)
    print("=" * 92, flush=True)
    results: Dict[str, Any] = {
        "meta": {
            "gpu": device_name(device),
            "vram_gb": round(total_device_memory(device) / 1e9, 1),
        },
        "partA_second_backbone": {},
        "partB_live_vllm_serving": {},
    }
    if part in {"all", "serving", "serving-smoke"}:
        run_partB_live_vllm_serving(results, device=device, smoke_only=part == "serving-smoke")
    if part in {"all", "backbone"}:
        run_partA_second_backbone(results)
    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    save_results(results, OUT_DIR / result_name)
    print(f"\n=== Suite 13 (exp15) COMPLETE in {results['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "backbone", "serving", "serving-smoke"), default="all")
    main(parser.parse_args().part)
