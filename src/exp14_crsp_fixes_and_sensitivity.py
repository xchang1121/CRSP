"""
Paper Reference: Section 6.2–6.3, Section 7.2, Tables 7, 8, 14, and Hyperparameter Sensitivity.
Suite 12 (exp14): CRSP Aligned-Reference Online Co-Presence Fix (Alg. 2, 3 Seeds),
                  Alg. 1 3-Seed Variance + Missing Post-RAG Noise Cell (Table 8),
                  Scaled-Steps Complete-EOS Alg. 1 (Table 14), and rho_max / lambda_null Sweeps.
===============================================================================================
Four targeted scientific closures on Qwen3-4B (M2RL-SFT):
  Part A — Algorithm 2 (Two-Stage TF-CRSP) Aligned-Reference Online Co-Presence Fix (3 seeds):
           Fixes the Stage-2 reference mismatch so pi_ref = p_{theta0, P_S1} receives the EXACT
           same co-present foreign distractors as the active policy P. Evaluates seeds {42, 108, 202}
           on IFEval96 (PreQuery & PostQuery) + tests L=128 TF-CRSP under +420 tok Post-RAG noise.
  Part B — Algorithm 1 (KV-Inv-CRSP, L=64) Missing 3-Seed & Post-RAG Noise Cells:
           3 seeds {42, 108, 202} on IFEval96 @ PostQuery (Table 7) + IFBench64 @ PostRAG (+420 tok
           distractor noise, filling the empty cell in Table 8).
  Part C — Complete-EOS Algorithm 1 Scaled-Steps Verification (Table 14, Limitation 2):
           Trains Complete-EOS Alg. 1 (IF & Math, L=64) for 100 steps (proportional to 974-tok traces)
           vs 45 steps, evaluating L=0 & L=4096 split [Math@PreQuery + IF@PostQuery] on IFEval48/IFBench32/MATH32.
  Part D — Hyperparameter Sensitivity Sweeps (rho_max & lambda_null):
           1) rho_max in {0.020, 0.035, 0.047, 0.080, 0.160, None} (fixed lambda_null=0.20)
           2) lambda_null in {0.0, 0.05, 0.20, 0.50, 1.00} (fixed rho_max=0.047)
           Logs 6-slot non-start mean G_ctx, cross-slot drift D_drift, off-domain Math KL interference,
           Signal-to-Interference Ratio (SIR), and dual-expert split-slot combined gain.
"""

import gc
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, "/content/cspd")
sys.path.insert(0, "/content/IFBench")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks import strip_thinking, verify_ifeval_response, verify_math_response
from cspd_core import ChatTemplateTokens, compute_response_logits_fast, get_qwen_template_tokens, pad_and_stack_train_batch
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
    init_anchored_sp,
)
from exp9_multiseed_cr_grpo_and_composition import (
    MATH_TASK_INST,
    batch_generate_slots,
    build_foreign_distractor_pool,
    eval_ifbench64_slots,
    eval_ifeval96_slots,
    harvest_verified_wins_with_anchors,
    load_datasets_exp9,
    sample_slot_view_cscr,
    train_stage1_tf3_selfboot,
)
from exp9b_postrl_crsp_and_composition import (
    cache_kv_pure_logit_targets,
    cache_postrl_teacher_top64,
    train_kv_distilled_l16_custom,
    train_postrl_cscr_sp,
)
from exp10_long_context_attenuation_and_composition import (
    build_long_context_bundles,
    build_null_anchor_pool,
    eval_config_on_val_cache,
)
from exp10c_fast_4096_e2e import run_ifbench_fast, run_ifeval_fast, run_math_fast
from exp12_official_cspd_and_eos_upgrade import (
    cache_complete_eos_teacher_top64,
    cache_kv_complete_eos_self_targets,
    eval_official_6slots,
    train_cscr_sp_fast_eos,
)
import evaluation_lib as ifbench_eval

STUDENT_ID = "Jackwang111/M2RL-SFT"
IF_TEACHER_ID = "Jackwang111/M2RL-RL_IF"
MATH_TEACHER_ID = "Jackwang111/M2RL-RL_Math"
OUT_DIR = "/content/cspd/exp14_results"
os.makedirs(OUT_DIR, exist_ok=True)
RESULT_PATH = os.path.join(OUT_DIR, "exp14_results.json")


def save_results(res: Dict[str, Any]):
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. FIXED Stage-2 Multi-Slot GRPO (Reference Policy Matches Co-Present Inputs!)
# ---------------------------------------------------------------------------

def train_stage2_tf2_aligned_ref(
    student, tokenizer, tmpl: ChatTemplateTokens, prompts_meta: List[Dict[str, Any]],
    train_pools: Dict[str, Any], task: str = "if", task_inst: str = IF_TASK_INST,
    init_sp: Optional[torch.Tensor] = None, num_vectors: int = 64, num_steps: int = 10,
    prompts_per_step: int = 4, group_size: int = 6, max_new_tokens: int = 768,
    lr_max: float = 0.0022, beta_kl: float = 0.05, lambda_inv: float = 0.25,
    max_rms: float = 0.045, foreign_pool: Optional[List[torch.Tensor]] = None,
    co_prob: float = 0.55, null_pool: Optional[List[Dict[str, Any]]] = None,
    lambda_null: float = 0.0, seed: int = 42, tag: str = "Alg2_AlignedRef",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Algorithm 2 Stage-2 Online Multi-Slot GRPO with STRICTLY ALIGNED Reference Policy:
      pi_ref = p_{theta0, init_sp} receives the EXACT same context AND co-present foreign
      distractors as the live policy sp (only swapping sp -> init_sp in sp_key[tidx]).
    """
    t0 = time.time()
    device = next(student.parameters()).device
    dtype = next(student.parameters()).dtype
    s_emb = student.get_input_embeddings()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    pad_vec = s_emb(torch.tensor([pad_id], device=device)).to(dtype).detach()

    if init_sp is not None:
        ref_sp = init_sp.detach().clone().to(device=device, dtype=torch.float32)
        sp = ref_sp.clone().requires_grad_(True)
    else:
        sp = init_anchored_sp(s_emb, tokenizer, task_inst, num_vectors=num_vectors, anchored=True)
        ref_sp = sp.detach().clone()

    opt = torch.optim.AdamW([sp], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    online_curve = []

    for step in range(1, num_steps + 1):
        rng_step = random.Random(seed * 1000 + step)
        prog = (step - 1) / max(1, num_steps - 1)
        lr = lr_max * 0.2 + 0.5 * (lr_max * 0.8) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        step_prompts = [prompts_meta[rng_step.randrange(len(prompts_meta))] for _ in range(prompts_per_step)]
        step_views = [
            sample_slot_view_cscr(rng_step, train_pools, sp.detach(), foreign_pool=foreign_pool, co_prob=co_prob)
            for _ in step_prompts
        ]

        student.eval()
        student.config.use_cache = True
        seq_e = []
        for pm, (skw, _) in zip(step_prompts, step_views):
            qi = tokenizer.encode(pm["prompt"], add_special_tokens=False)
            e, _, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, None, device=device, model_dtype=dtype, **skw)
            for _ in range(group_size):
                seq_e.append(e.squeeze(0))
        ml = max(x.size(0) for x in seq_e)
        bs = len(seq_e)
        padded = pad_vec.expand(bs, ml, seq_e[0].size(1)).clone()
        am = torch.zeros((bs, ml), dtype=torch.long, device=device)
        for i, x in enumerate(seq_e):
            L = x.size(0)
            padded[i, ml - L :, :] = x
            am[i, ml - L :] = 1

        torch.manual_seed(seed * 100 + step)
        with torch.no_grad():
            out_ids = student.generate(
                inputs_embeds=padded, attention_mask=am, max_new_tokens=max_new_tokens,
                pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id,
                use_cache=True, do_sample=True, temperature=0.85, top_p=0.95, top_k=20,
            )
        outs = [tokenizer.decode(row, skip_special_tokens=True) for row in out_ids]
        del padded, am, out_ids

        samples_to_opt = []
        tot_r, tot_strict, tot_closed = 0.0, 0, 0
        for p_i, (pm, (skw, sp_key)) in enumerate(zip(step_prompts, step_views)):
            grp = outs[p_i * group_size : (p_i + 1) * group_size]
            rewards = []
            for resp in grp:
                closed = "</think>" in resp
                if task == "if":
                    strict, inst_r = verify_ifeval_response(resp, pm["iids"], pm["kwargs"])
                    if not closed:
                        strict = False
                    rew = (0.5 * float(strict) + 0.5 * inst_r) if closed else (0.2 * inst_r - 0.2)
                else:
                    strict = closed and verify_math_response(resp, pm["answer"])
                    rew = (1.0 if strict else 0.0) if closed else -0.25
                rewards.append(rew)
                tot_r += rew; tot_strict += int(strict); tot_closed += int(closed)
            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
            if std_r < 1e-4:
                continue
            qi = tokenizer.encode(pm["prompt"], add_special_tokens=False)
            tidx = 0
            for idx_item, t_item in enumerate(skw[sp_key]):
                if t_item.data_ptr() == sp.detach().data_ptr() or torch.equal(t_item, sp.detach()):
                    tidx = idx_item
                    break
            for resp, rew in zip(grp, rewards):
                adv = (rew - mean_r) / (std_r + 1e-4)
                ri = tokenizer.encode(resp, add_special_tokens=False)[:640]
                if len(ri) >= 12 and abs(adv) > 0.05:
                    samples_to_opt.append((qi, ri, adv, skw, sp_key, tidx))

        mean_kl = 0.0
        if samples_to_opt:
            # ALIGNED REFERENCE: Keep ALL co-present distractors & context identical; swap ONLY sp -> ref_sp!
            ref_lps = []
            with torch.no_grad():
                for qi, ri, _, skw, sp_key, tidx in samples_to_opt:
                    kw_ref = dict(skw)
                    ref_list = list(skw[sp_key])
                    ref_list[tidx] = ref_sp
                    kw_ref[sp_key] = ref_list
                    e_r, l_r, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **kw_ref)
                    zr = compute_response_logits_fast(student, e_r, l_r)[0]
                    lb_m = l_r[0, 1:][l_r[0, 1:] != -100]
                    ref_lps.append(F.log_softmax(zr, dim=-1).gather(-1, lb_m.unsqueeze(-1)).squeeze(-1).detach())
                    del e_r, l_r, zr

            student.config.use_cache = False
            student.train()
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            opt.zero_grad()
            n_opt = len(samples_to_opt)
            for (qi, ri, adv, skw, sp_key, tidx), r_lp in zip(samples_to_opt, ref_lps):
                kw_cur = dict(skw)
                cur_list = list(skw[sp_key])
                cur_list[tidx] = sp
                kw_cur[sp_key] = cur_list
                ec, lc, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **kw_cur)
                e0, l0, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, sp_sys_start=[sp], device=device, model_dtype=dtype)
                be, bm, bl = pad_and_stack_train_batch([e0, ec], [l0, lc], pad_vec)
                z0, zc = compute_response_logits_fast(student, be, bl, attention_mask=bm)
                mc_lbl = bl[1, 1:][bl[1, 1:] != -100]
                cur_lp = F.log_softmax(zc, dim=-1).gather(-1, mc_lbl.unsqueeze(-1)).squeeze(-1)
                n_tok = min(cur_lp.size(0), r_lp.size(0))
                log_ratio = (r_lp[:n_tok] - cur_lp[:n_tok]).clamp(-10.0, 10.0)
                kl_est = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
                l_inv = cross_context_invariance_kl(z0, zc, topk=32)
                pg_loss = -(adv * cur_lp[:n_tok].mean()) + beta_kl * kl_est + lambda_inv * l_inv
                (pg_loss / n_opt).backward()
                mean_kl += float(kl_est.item()) / n_opt
                del be, bm, bl, z0, zc

            if null_pool and lambda_null > 0.0:
                for _ in range(2):
                    ni = null_pool[rng_step.randrange(len(null_pool))]
                    skw_n, _ = sample_slot_view_cscr(rng_step, train_pools, sp, foreign_pool=foreign_pool, co_prob=co_prob)
                    en, ln, _ = build_multislot_sp_inputs(s_emb, tmpl, ni["q_ids"], ni["r_ids"], device=device, model_dtype=dtype, **skw_n)
                    zn = compute_response_logits_fast(student, en, ln)[0]
                    ati, atp, aent = ni["anc_ti"].to(device), ni["anc_tp"].float().to(device), ni["anc_ent"].to(device)
                    na = min(zn.size(0), ati.size(0))
                    ce_n = -(atp[:na] * F.log_softmax(zn[:na], dim=-1).gather(-1, ati[:na])).sum(dim=-1)
                    kl_n = (ce_n - aent[:na]).clamp_min(0.0).mean()
                    (lambda_null * kl_n / 2.0).backward()
                    del en, ln, zn

            torch.nn.utils.clip_grad_norm_([sp], 1.0)
            opt.step()
            clamp_sp_rms_(sp, max_rms)
            student.gradient_checkpointing_disable()
            student.eval()
            student.config.use_cache = True

        rec = {
            "step": step, "mean_reward": round(tot_r / max(1, bs), 4),
            "strict_pct": round(100.0 * tot_strict / max(1, bs), 1),
            "kl_to_ref": round(mean_kl, 4),
            "rms": round(float(sp.detach().pow(2).mean().sqrt().item()), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        online_curve.append(rec)
        if step in (1, 5, num_steps):
            print(f"  [{tag:26s}] step {step:2d}/{num_steps} | rew={rec['mean_reward']:.3f} | kl={rec['kl_to_ref']:.4f} | rms={rec['rms']:.4f} | t={rec['elapsed_sec']}s", flush=True)

    return sp.detach().clone(), {
        "tag": tag, "num_vectors": num_vectors, "aligned_ref": True,
        "final_rms": round(float(sp.detach().pow(2).mean().sqrt().item()), 5),
        "max_kl_to_ref": round(max(r["kl_to_ref"] for r in online_curve), 4),
        "mean_kl_to_ref": round(sum(r["kl_to_ref"] for r in online_curve) / len(online_curve), 4),
        "train_sec": round(time.time() - t0, 1), "online_curve": online_curve,
    }


def eval_ifbench64_postrag(model, tokenizer, tmpl, eval_ctx, inps64, sp: torch.Tensor, tag: str = "") -> Dict[str, Any]:
    """Evaluate IFBench64 with +420 tok irrelevant RAG distractor block (Post-RAG adversarial slot)."""
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
    outs = batch_generate_slots(
        model, tokenizer, tmpl, [x.prompt for x in inps64],
        sys_text_ids=eval_ctx["persona_ids"], rag_ids=eval_ctx["rag_ids"],
        sp_pre_query=[sp], batch_size=(16 if vram_gb < 30.0 else 32), max_new_tokens=2048, seed=42,
    )
    res_map = {}
    closed = 0
    for inp, r in zip(inps64, outs):
        closed += int("</think>" in r)
        res_map[inp.prompt] = strip_thinking(r)
    s_ok = sum(int(ifbench_eval.test_instruction_following_strict(inp, res_map).follow_all_instructions) for inp in inps64)
    inst_l = []
    for inp in inps64:
        inst_l.extend(ifbench_eval.test_instruction_following_strict(inp, res_map).follow_instruction_list)
    n = len(inps64)
    res = {
        "prompt_strict": round(100.0 * s_ok / n, 2),
        "inst_strict": round(100.0 * sum(inst_l) / max(1, len(inst_l)), 2),
        "n_strict": s_ok, "n_total": n, "closed_think": closed,
        "closed_acc": round(100.0 * s_ok / max(1, closed), 2),
        "eval_sec": round(time.time() - t0, 1),
    }
    print(f"  [IFB64 PostRAG | {tag:30s}] strict={res['prompt_strict']:5.2f}% ({s_ok:2d}/{n}) | closed={closed:2d}/{n} ({res['closed_acc']:5.1f}%) | t={res['eval_sec']}s", flush=True)
    return res


@torch.no_grad()
def measure_offdomain_interference_kl(
    student, tokenizer, tmpl, eval_ctx, val_cache, sp: torch.Tensor, slot: str = "post_query"
) -> float:
    """Measure Top-32 KL shift caused by mounting `sp` on an off-domain validation set."""
    device = next(student.parameters()).device
    dtype = next(student.parameters()).dtype
    s_emb = student.get_input_embeddings()
    ctx_kw = dict(sys_text_ids=eval_ctx["persona_ids"], history_turns_ids=eval_ctx["history_ids"])
    sp_kw = dict(sp_post_query=[sp]) if slot == "post_query" else dict(sp_pre_query=[sp])
    kls = []
    for item in val_cache:
        qi, ri = item["q_ids"], item["r_ids"]
        eb, lb, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **ctx_kw)
        zb = compute_response_logits_fast(student, eb, lb)[0]
        pb = F.softmax(zb, dim=-1)
        tp, ti = torch.topk(pb, 32, dim=-1)
        tp = tp / tp.sum(dim=-1, keepdim=True)
        ent = -(tp * tp.clamp_min(1e-9).log()).sum(dim=-1)
        del eb, lb, zb, pb

        es, ls, _ = build_multislot_sp_inputs(s_emb, tmpl, qi, ri, device=device, model_dtype=dtype, **ctx_kw, **sp_kw)
        zs = compute_response_logits_fast(student, es, ls)[0]
        n = min(zs.size(0), ti.size(0))
        lps = F.log_softmax(zs[:n], dim=-1)
        ce = -(tp[:n] * lps.gather(-1, ti[:n])).sum(dim=-1)
        kls.append((ce - ent[:n]).clamp_min(0.0).mean().item())
        del es, ls, zs, lps
    return round(sum(kls) / max(1, len(kls)), 5)


def main():
    t_start = time.time()
    print("=" * 92, flush=True)
    print("Suite 12 (exp14): CRSP Aligned-Ref Fix, 3-Seed Alg1, Scaled-Steps EOS & Hyperparam Sweeps", flush=True)
    print("=" * 92, flush=True)

    # Cap generation batch sizes safely on 24GB GPUs (e.g., L4) without affecting A100/80GB speed
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) < 30.0:
        import exp9_multiseed_cr_grpo_and_composition as _e9
        _orig_bgs = _e9.batch_generate_slots
        def _capped_bgs(*args, **kwargs):
            kwargs["batch_size"] = min(int(kwargs.get("batch_size", 16)), 16)
            return _orig_bgs(*args, **kwargs)
        _e9.batch_generate_slots = _capped_bgs
        globals()["batch_generate_slots"] = _capped_bgs
        print("  [VRAM Guard] 24GB GPU detected -> capped slot generation batch_size to 16", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    tmpl = get_qwen_template_tokens(tokenizer)
    if_train96, ifeval_test96, ifbench64, math_train64, math_test48, _, _, _ = load_datasets_exp9()

    eval_ctx = {
        "persona_ids": tokenizer.encode(EVAL_PERSONA, add_special_tokens=False),
        "history_ids": [
            (tokenizer.encode(u, add_special_tokens=False), tokenizer.encode(a, add_special_tokens=False))
            for u, a in EVAL_HISTORY_TURNS
        ],
        "rag_ids": tokenizer.encode(EVAL_RAG_BLOCK, add_special_tokens=False),
    }
    train_stream_text = " ".join(TRAIN_PERSONAS + [u + " " + a for u, a in TRAIN_DIALOG_TURNS] + TRAIN_RAG_CHUNKS)
    train_pools = {
        "personas": [tokenizer.encode(p, add_special_tokens=False) for p in TRAIN_PERSONAS],
        "turns": [(tokenizer.encode(u, add_special_tokens=False), tokenizer.encode(a, add_special_tokens=False)) for u, a in TRAIN_DIALOG_TURNS],
        "rags": [tokenizer.encode(r, add_special_tokens=False) for r in TRAIN_RAG_CHUNKS],
        "stream": tokenizer.encode(train_stream_text, add_special_tokens=False),
    }

    results: Dict[str, Any] = {
        "meta": {"model": STUDENT_ID, "gpu": torch.cuda.get_device_name(0), "seeds": [42, 108, 202]},
        "partA_alg2_aligned_ref_3seed": {"per_seed": {}, "summary": {}, "l128_postrag": {}},
        "partB_alg1_3seed_and_postrag": {"per_seed_ifeval96": {}, "summary_ifeval96": {}, "ifbench64_postrag": {}},
        "partC_eos_alg1_100steps": {"training": {}, "e2e": {}},
        "partD_sensitivity_rho_max": {},
        "partD_sensitivity_lambda_null": {},
    }
    save_results(results)

    # ------------------------------------------------------------------
    # PHASE 0: Cache Post-RL Teacher Top-64 (512-trunc & Complete-EOS)
    # ------------------------------------------------------------------
    print("\n--- PHASE 0: Caching Post-RL Teacher Top-64 (512-Trunc & Complete-EOS) ---", flush=True)
    if_train_prompts = [x["prompt"] for x in if_train96[:64]]
    if_val_prompts = [x["prompt"] for x in ifeval_test96[:24]]
    math_train_prompts = [x["prompt"] for x in math_train64[:48]]
    math_val_prompts = [x["prompt"] for x in math_test48[:24]]

    if_trunc_all = cache_postrl_teacher_top64(
        IF_TEACHER_ID, tokenizer, tmpl, if_train_prompts + if_val_prompts,
        max_resp_gen=768, max_resp_trunc=512, topk=64, seed=777, tag="IF_T_512",
    )
    if_tr512, if_val512 = if_trunc_all[:len(if_train_prompts)], if_trunc_all[-24:]

    math_trunc_all = cache_postrl_teacher_top64(
        MATH_TEACHER_ID, tokenizer, tmpl, math_train_prompts + math_val_prompts,
        max_resp_gen=768, max_resp_trunc=512, topk=64, seed=888, tag="Math_T_512",
    )
    math_tr512, math_val512 = math_trunc_all[:len(math_train_prompts)], math_trunc_all[-24:]

    if_eos_tr, s_ieos = cache_complete_eos_teacher_top64(
        IF_TEACHER_ID, tokenizer, tmpl, if_train96[:88], domain="if", max_resp_gen=1536, max_keep=64, seed=777, tag="IF_T_EOS"
    )
    math_eos_tr, s_meos = cache_complete_eos_teacher_top64(
        MATH_TEACHER_ID, tokenizer, tmpl, math_train64[:64], domain="math", max_resp_gen=1536, max_keep=56, seed=888, tag="Math_T_EOS"
    )
    results["partC_eos_alg1_100steps"]["teacher_cache_stats"] = {"if": s_ieos, "math": s_meos}

    # Load frozen student
    print(f"\n--- Loading Frozen Backbone: {STUDENT_ID} ---", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    student.eval()
    for p in student.parameters():
        p.requires_grad = False
    s_emb = student.get_input_embeddings()
    foreign_pool = build_foreign_distractor_pool(s_emb, tokenizer, num_vectors=64, seed=77)
    null_for_if = build_null_anchor_pool(student, tmpl, math_tr512, max_items=24, topk=32)
    null_for_math = build_null_anchor_pool(student, tmpl, if_tr512, max_items=24, topk=32)

    # ------------------------------------------------------------------
    # PART A: Algorithm 2 Aligned-Reference Online Co-Presence Fix (3 Seeds)
    # ------------------------------------------------------------------
    print("\n--- PART A: Alg. 2 (Two-Stage TF-CRSP) Aligned-Reference Co-Presence Fix (3 Seeds) ---", flush=True)
    wins_if, h_stat = harvest_verified_wins_with_anchors(
        student, tokenizer, tmpl, if_train96, task="if", n_samples=3, seed=202, tag="Harvest_IF"
    )
    results["partA_alg2_aligned_ref_3seed"]["harvest"] = h_stat

    pre_scores, post_scores, post_closed, max_kls = [], [], [], []
    for sd in (42, 108, 202):
        sp_s1, m_s1 = train_stage1_tf3_selfboot(
            student, tokenizer, tmpl, wins_if, train_pools, IF_TASK_INST,
            num_vectors=64, num_updates=24, batch_size=10, lr_max=0.0055,
            lambda_anc=0.55, lambda_inv=0.35, max_rms=0.045,
            foreign_pool=foreign_pool, co_prob=0.55, null_pool=null_for_if, lambda_null=0.15,
            seed=sd, tag=f"Alg2_S1_s{sd}",
        )
        sp_s2, m_s2 = train_stage2_tf2_aligned_ref(
            student, tokenizer, tmpl, if_train96, train_pools, task="if", task_inst=IF_TASK_INST,
            init_sp=sp_s1, num_vectors=64, num_steps=10, prompts_per_step=4, group_size=6,
            lr_max=0.0022, beta_kl=0.05, lambda_inv=0.25, max_rms=0.045,
            foreign_pool=foreign_pool, co_prob=0.55, null_pool=null_for_if, lambda_null=0.15,
            seed=sd, tag=f"Alg2_S2_Aligned_s{sd}",
        )
        ev_pre = eval_ifeval96_slots(student, tokenizer, tmpl, eval_ctx, ifeval_test96, sp_pre_query=[sp_s2], tag=f"Alg2_Aligned_s{sd}_PreQ")
        ev_post = eval_ifeval96_slots(student, tokenizer, tmpl, eval_ctx, ifeval_test96, sp_post_query=[sp_s2], tag=f"Alg2_Aligned_s{sd}_PostQ")
        pre_scores.append(ev_pre["prompt_strict"])
        post_scores.append(ev_post["prompt_strict"])
        post_closed.append(ev_post["closed_acc"])
        max_kls.append(m_s2["max_kl_to_ref"])
        results["partA_alg2_aligned_ref_3seed"]["per_seed"][str(sd)] = {
            "s1_meta": m_s1, "s2_meta": m_s2, "pre_query": ev_pre, "post_query": ev_post,
        }
        save_results(results)

    results["partA_alg2_aligned_ref_3seed"]["summary"] = {
        "pre_query_mean": round(statistics.mean(pre_scores), 2),
        "pre_query_std": round(statistics.stdev(pre_scores), 2),
        "pre_query_list": pre_scores,
        "post_query_mean": round(statistics.mean(post_scores), 2),
        "post_query_std": round(statistics.stdev(post_scores), 2),
        "post_query_list": post_scores,
        "post_query_closed_acc_mean": round(statistics.mean(post_closed), 2),
        "max_kl_to_ref_mean": round(statistics.mean(max_kls), 4),
    }
    print("  [Alg2 Aligned-Ref 3-Seed Summary]", results["partA_alg2_aligned_ref_3seed"]["summary"], flush=True)

    # Also test higher-capacity Teacher-Free Alg. 2 (L=128) under +420 tok Post-RAG noise (Limitation 3)
    sp_tf128_s1, _ = train_stage1_tf3_selfboot(
        student, tokenizer, tmpl, wins_if, train_pools, IF_TASK_INST,
        num_vectors=128, num_updates=28, batch_size=10, lr_max=0.005,
        lambda_anc=0.55, lambda_inv=0.35, max_rms=0.040, seed=42, tag="Alg2_L128_S1",
    )
    sp_tf128_s2, m_tf128 = train_stage2_tf2_aligned_ref(
        student, tokenizer, tmpl, if_train96, train_pools, task="if", task_inst=IF_TASK_INST,
        init_sp=sp_tf128_s1, num_vectors=128, num_steps=10, prompts_per_step=4, group_size=6,
        lr_max=0.0020, beta_kl=0.05, lambda_inv=0.25, max_rms=0.040, seed=42, tag="Alg2_L128_S2",
    )
    results["partA_alg2_aligned_ref_3seed"]["l128_postrag"] = {
        "meta": m_tf128,
        "ifbench64_postquery": eval_ifbench64_slots(student, tokenizer, tmpl, eval_ctx, ifbench64, sp_post_query=[sp_tf128_s2], tag="Alg2_L128_PostQ"),
        "ifbench64_postrag_420": eval_ifbench64_postrag(student, tokenizer, tmpl, eval_ctx, ifbench64, sp_tf128_s2, "Alg2_L128_PostRAG"),
    }
    save_results(results)

    # ------------------------------------------------------------------
    # PART B: Algorithm 1 (L=64) 3-Seed Variance (Table 7) + Post-RAG Noise (Table 8)
    # ------------------------------------------------------------------
    print("\n--- PART B: Alg. 1 (KV-Inv-CRSP, L=64) 3-Seed IFEval96 & Post-RAG Noise ---", flush=True)
    kv_if512, _ = train_kv_distilled_l16_custom(
        student, tokenizer, tmpl, if_tr512, inst_text=IF_TASK_INST,
        num_kv_tokens=16, num_updates=45, batch_size=12, lr_max=0.022, seed=42, tag="KVPD_IF_512",
    )
    kv_math512, _ = train_kv_distilled_l16_custom(
        student, tokenizer, tmpl, math_tr512, inst_text=MATH_TASK_INST,
        num_kv_tokens=16, num_updates=45, batch_size=12, lr_max=0.020, seed=42, tag="KVPD_Math_512",
    )
    kv_if512_self = cache_kv_pure_logit_targets(
        student, tokenizer, tmpl, kv_if512, if_train_prompts, max_resp_gen=768, max_resp_trunc=512, topk=64, seed=606, tag="KV_IF512_Self"
    )
    kv_math512_self = cache_kv_pure_logit_targets(
        student, tokenizer, tmpl, kv_math512, math_train_prompts, max_resp_gen=768, max_resp_trunc=512, topk=64, seed=607, tag="KV_Math512_Self"
    )
    # Fixed Math Alg1 expert for dual-expert sensitivity evaluation in Part D
    sp_math_ref, _ = train_postrl_cscr_sp(
        student, tokenizer, tmpl, kv_math512_self, train_pools, MATH_TASK_INST,
        num_vectors=64, num_updates=45, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=0.047,
        foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_math, lambda_null=0.35, seed=42, tag="Alg1_Math_Ref",
    )

    alg1_s_scores, alg1_s_closed = [], []
    for sd in (42, 108, 202):
        sp_a1, m_a1 = train_postrl_cscr_sp(
            student, tokenizer, tmpl, kv_if512_self, train_pools, IF_TASK_INST,
            num_vectors=64, num_updates=45, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=0.047,
            foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_if, lambda_null=0.20, seed=sd, tag=f"Alg1_IF_L64_s{sd}",
        )
        ev = eval_ifeval96_slots(student, tokenizer, tmpl, eval_ctx, ifeval_test96, sp_post_query=[sp_a1], tag=f"Alg1_L64_s{sd}_PostQ")
        alg1_s_scores.append(ev["prompt_strict"])
        alg1_s_closed.append(ev["closed_acc"])
        results["partB_alg1_3seed_and_postrag"]["per_seed_ifeval96"][str(sd)] = {"meta": m_a1, "ifeval96_postquery": ev}
        if sd == 42:
            results["partB_alg1_3seed_and_postrag"]["ifbench64_postrag"] = eval_ifbench64_postrag(
                student, tokenizer, tmpl, eval_ctx, ifbench64, sp_a1, "Alg1_L64_PostRAG_420"
            )
        save_results(results)

    results["partB_alg1_3seed_and_postrag"]["summary_ifeval96"] = {
        "post_query_mean": round(statistics.mean(alg1_s_scores), 2),
        "post_query_std": round(statistics.stdev(alg1_s_scores), 2),
        "post_query_list": alg1_s_scores,
        "closed_acc_mean": round(statistics.mean(alg1_s_closed), 2),
    }
    print("  [Alg1 L=64 3-Seed Summary]", results["partB_alg1_3seed_and_postrag"]["summary_ifeval96"], flush=True)

    # ------------------------------------------------------------------
    # PART C: Complete-EOS Algorithm 1 Scaled to 100 Steps (Table 14)
    # ------------------------------------------------------------------
    print("\n--- PART C: Complete-EOS Alg. 1 Scaled to 100 Steps (vs 45 Steps, Table 14) ---", flush=True)
    kv_if_eos, m_kie = train_kv_distilled_l16_custom(
        student, tokenizer, tmpl, if_eos_tr, inst_text=IF_TASK_INST,
        num_kv_tokens=16, num_updates=45, batch_size=10, lr_max=0.022, seed=42, tag="KVPD_IF_EOS",
    )
    kv_math_eos, m_kme = train_kv_distilled_l16_custom(
        student, tokenizer, tmpl, math_eos_tr, inst_text=MATH_TASK_INST,
        num_kv_tokens=16, num_updates=45, batch_size=10, lr_max=0.020, seed=42, tag="KVPD_Math_EOS",
    )
    kv_if_eos_self, s_self_if = cache_kv_complete_eos_self_targets(
        student, tokenizer, tmpl, kv_if_eos, [x["prompt"] for x in if_train96[:72]], max_resp_gen=1536, max_keep=56, seed=606, tag="KV_IF_Self_EOS"
    )
    kv_math_eos_self, s_self_m = cache_kv_complete_eos_self_targets(
        student, tokenizer, tmpl, kv_math_eos, [x["prompt"] for x in math_train64[:64]], max_resp_gen=1536, max_keep=48, seed=607, tag="KV_Math_Self_EOS"
    )
    sp_alg1_if_100, m_ai100 = train_cscr_sp_fast_eos(
        student, tokenizer, tmpl, kv_if_eos_self, train_pools, IF_TASK_INST,
        num_vectors=64, num_updates=100, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=0.047,
        foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_if, lambda_null=0.25, seed=42, tag="Alg1_IF_EOS_100st",
    )
    sp_alg1_math_100, m_am100 = train_cscr_sp_fast_eos(
        student, tokenizer, tmpl, kv_math_eos_self, train_pools, MATH_TASK_INST,
        num_vectors=64, num_updates=100, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=0.047,
        foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_math, lambda_null=0.35, seed=42, tag="Alg1_Math_EOS_100st",
    )
    results["partC_eos_alg1_100steps"]["training"] = {
        "self_if": s_self_if, "self_math": s_self_m, "alg1_if_100": m_ai100, "alg1_math_100": m_am100,
    }
    ctx_bundles = build_long_context_bundles(tokenizer, tmpl, [0, 4096])
    ifeval48, ifbench32, math32 = ifeval_test96[:48], ifbench64[:32], math_test48[:32]
    for L in (0, 4096):
        results["partC_eos_alg1_100steps"]["e2e"][str(L)] = {
            "MATH32": run_math_fast(student, tokenizer, tmpl, ctx_bundles[L], math32, mode="sp", sp_pre_query=[sp_alg1_math_100], sp_post_query=[sp_alg1_if_100], tag=f"Alg1_EOS100_L{L}_MATH32"),
            "IFBench32": run_ifbench_fast(student, tokenizer, tmpl, ctx_bundles[L], ifbench32, mode="sp", sp_pre_query=[sp_alg1_math_100], sp_post_query=[sp_alg1_if_100], tag=f"Alg1_EOS100_L{L}_IFB32"),
            "IFEval48": run_ifeval_fast(student, tokenizer, tmpl, ctx_bundles[L], ifeval48, mode="sp", sp_pre_query=[sp_alg1_math_100], sp_post_query=[sp_alg1_if_100], tag=f"Alg1_EOS100_L{L}_IFE48"),
        }
        save_results(results)

    # ------------------------------------------------------------------
    # PART D: Hyperparameter Sensitivity Sweeps (rho_max & lambda_null)
    # ------------------------------------------------------------------
    print("\n--- PART D: CRSP Hyperparameter Sensitivity Sweeps (rho_max & lambda_null) ---", flush=True)
    ctx_4096 = ctx_bundles[4096]
    base_if_4k, _ = eval_config_on_val_cache(student, tmpl, if_val512, ctx_4096, mode="base")
    base_m_4k, _ = eval_config_on_val_cache(student, tmpl, math_val512, ctx_4096, mode="base")

    def eval_sensitivity_point(sp_if_cand: torch.Tensor, meta: Dict[str, Any], label: str) -> Dict[str, Any]:
        s6 = eval_official_6slots(student, tokenizer, tmpl, if_val512, sp_if_cand, tag=label)
        non_start_keys = ["PostSys", "PreQuery_MultiTurn", "PostRAG", "PostQuery", "LongOffset_Combined"]
        mean_ns = round(sum(s6[k]["g_vs_slot"] for k in non_start_keys) / len(non_start_keys), 2)
        mean_drift = round(sum(s6[k]["drift_kl_vs_start"] for k in non_start_keys) / len(non_start_keys), 5)
        off_math_kl = measure_offdomain_interference_kl(student, tokenizer, tmpl, eval_ctx, math_val512, sp_if_cand, slot="post_query")
        on_if_kl = measure_offdomain_interference_kl(student, tokenizer, tmpl, eval_ctx, if_val512, sp_if_cand, slot="post_query")
        sir = round(on_if_kl / max(1e-5, off_math_kl), 2)
        # Dual-expert 4096 split [Math@PreQuery + IF_cand@PostQuery]
        d_if, _ = eval_config_on_val_cache(student, tmpl, if_val512, ctx_4096, mode="sp", sp_pre_query=[sp_math_ref], sp_post_query=[sp_if_cand])
        d_m, _ = eval_config_on_val_cache(student, tmpl, math_val512, ctx_4096, mode="sp", sp_pre_query=[sp_math_ref], sp_post_query=[sp_if_cand])
        g_if_4k = round(100.0 * (1.0 - d_if["kl"] / base_if_4k["kl"]), 2)
        g_m_4k = round(100.0 * (1.0 - d_m["kl"] / base_m_4k["kl"]), 2)
        out = {
            "final_rms": meta["final_rms"],
            "start_g": s6["Start_Clean"]["g_vs_slot"],
            "non_start_mean_g": mean_ns,
            "post_query_g": s6["PostQuery"]["g_vs_slot"],
            "mean_drift_kl": mean_drift,
            "on_domain_if_kl": on_if_kl,
            "off_domain_math_kl": off_math_kl,
            "sir": sir,
            "dual_4k_if_g": g_if_4k,
            "dual_4k_math_g": g_m_4k,
        }
        print(
            f"  [Sens {label:16s}] rms={out['final_rms']:.4f} | NS-G={mean_ns:+5.1f}% | drift={mean_drift:.4f} | "
            f"offMathKL={off_math_kl:.4f} | SIR={sir:4.2f}x | Dual4k(IF/M)={g_if_4k:+5.1f}%/{g_m_4k:+5.1f}%",
            flush=True,
        )
        return out

    # Sweep 1: rho_max (fixed lambda_null=0.20)
    for rho in (0.020, 0.035, 0.047, 0.080, 0.160, 9.99):
        lbl = "unbounded" if rho > 1.0 else f"{rho:.3f}"
        sp_c, m_c = train_cscr_sp_fast_eos(
            student, tokenizer, tmpl, kv_if512_self, train_pools, IF_TASK_INST,
            num_vectors=64, num_updates=45, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=rho,
            foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_if, lambda_null=0.20, seed=42, tag=f"rho_{lbl}",
        )
        results["partD_sensitivity_rho_max"][lbl] = eval_sensitivity_point(sp_c, m_c, f"rho={lbl}")
        save_results(results)

    # Sweep 2: lambda_null (fixed rho_max=0.047)
    for lnull in (0.0, 0.05, 0.20, 0.50, 1.00):
        lbl = f"{lnull:.2f}"
        sp_c, m_c = train_cscr_sp_fast_eos(
            student, tokenizer, tmpl, kv_if512_self, train_pools, IF_TASK_INST,
            num_vectors=64, num_updates=45, batch_size=10, lr_max=0.007, lambda_inv=0.35, max_rms=0.047,
            foreign_pool=foreign_pool, co_prob=0.60, null_pool=null_for_if, lambda_null=lnull, seed=42, tag=f"lnull_{lbl}",
        )
        results["partD_sensitivity_lambda_null"][lbl] = eval_sensitivity_point(sp_c, m_c, f"lnull={lbl}")
        save_results(results)

    results["total_elapsed_sec"] = round(time.time() - t_start, 1)
    save_results(results)
    print(f"\n=== Suite 12 (exp14) COMPLETE in {results['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
