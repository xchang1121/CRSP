"""
Paper Reference: Section 5.2, Section 7.3, Table 5, Table 15, Fig. 7 & Fig. 13(c).
Suite 11 (exp13): Complete Micro-RAG & Full-Doc RAG 2x2 Ablation (5 Domains + OOD),
                  Micro-RAG Granularity/Placement Study, and Long-Context Prefix-Randomized
                  Private-Document KV-PD Training Verification (0 -> 4096 tokens).
=========================================================================================
Addresses four direct scientific controls on unseen private enterprise documents:
  Part A — Full 5-Domain Auto-Routed 2x2 Ablation (172 in-domain + 24 OOD queries):
           1) AutoRouter + Micro-RAG Only (all 5 domains + OOD)
           2) AutoRouter + KV-PD (L=16) Only
           3) AutoRouter + KV-PD (L=16) + Micro-RAG (Simultaneous, No Intent Split)
           4) AutoRouter + Card-Aware KV-PD (L=16) + Micro-RAG (Simultaneous, No Intent Split)
           5) AutoRouter + KV-PD (L=16) + Micro-RAG (Intent-Split baseline)
           6) AutoRouter + Full-Doc RAG (No-Think) & Full-Doc RAG (Thinking)
           Logs rule/fact/OOD accuracy, exact mean prompt tokens, and wall-time latency.
  Part B — Micro-RAG Granularity & Placement Ablation on HeliosPay v4.2 (L=0 & L=4096):
           Compares Keyword Snippet (~25 tok), Full Constant Card (~95 tok), Full Manual @ Start,
           and Full Manual @ PreQuery (both No-Think and Thinking).
  Part C — Long-Context (0 / 1024 / 2048 / 4096) Table 15 Completion & Prefix-Randomized KV-PD:
           Fills Micro-RAG Only (Snippet & Card) and Full Manual @ PreQuery across 0..4096, and
           trains Long-Context Prefix-Randomized KV-PD (L_kv=32, random 0..2048 history prefixes)
           to test whether >=1024 rule collapse is training distribution mismatch or structural limit.
"""

import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from device_backend import (
    load_model_on_device,
    resolve_device,
    runtime_info,
    total_device_memory,
)
from experiment_config import (
    STUDENT_ID as MODEL_ID,
    experiment_output_dir,
    model_reference,
    write_experiment_json,
)
from cspd_core import ChatTemplateTokens, get_qwen_template_tokens, length_normalized_nll_loss
from domain_docs_data import DOC_A_TEXT, build_domain_datasets, grade_domain_response
from domain_docs_extended import (
    ALL_5_DOCS,
    DOMAIN_DESCRIPTORS,
    MICRO_RAG_CARDS,
    OOD_24_QUESTIONS,
    build_all_5_datasets,
    grade_extended_response,
    grade_ood_response,
)
from exp4_doc_cl_breakthroughs import gen_unified, train_kv_prefix_doc
from exp5_doc_cl_stress_tests import DOM5, ZeroOracleDomainRouter, is_rule_question
from exp10_long_context_attenuation_and_composition import (
    batch_generate_kv_longctx,
    build_long_context_bundles,
    build_longctx_ids_for_kv,
    load_nonrepeating_prose_stream,
    retrieve_micro_rag_snippet,
)
from kv_prefix_core import (
    build_chat_ids_for_kv,
    forward_backbone_with_kv_prefix,
    forward_with_kv_prefix,
    init_kv_prefix_from_tokens,
)


OUT_DIR = experiment_output_dir("exp13_results")
RESULT_PATH = OUT_DIR / "exp13_results.json"


def save_results(res: Dict[str, Any]):
    write_experiment_json(RESULT_PATH, res, indent=2)


# ---------------------------------------------------------------------------
# 1. Card-Aware KV-PD Trainer (Eliminates Simultaneous Micro-RAG Interference)
# ---------------------------------------------------------------------------

def train_kv_prefix_doc_card_aware(
    model, tokenizer, tmpl: ChatTemplateTokens,
    train_items: List[Dict[str, Any]],
    doc_text: str,
    card_text: str,
    num_kv_tokens: int = 16,
    num_updates: int = 80,
    batch_size: int = 16,
    micro_batch: int = 4,
    lr_max: float = 0.03,
    card_prob: float = 0.50,
    seed: int = 42,
    tag: str = "KV_CardAware",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Train KV-PD with 50% probability of Micro-RAG card in the system turn so both coexist cleanly."""
    t0 = time.time()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    nt_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    doc_ids = tokenizer.encode(doc_text, add_special_tokens=False)
    card_ids = tokenizer.encode(card_text, add_special_tokens=False)
    kv = init_kv_prefix_from_tokens(model, doc_ids, num_kv_tokens=num_kv_tokens)
    init_kv = kv.detach().clone()

    tok_plain, tok_card = [], []
    for it in train_items:
        q_ids = tokenizer.encode(it["question"], add_special_tokens=False)
        r_ids = tokenizer.encode(it["gold_answer"], add_special_tokens=False) + tmpl.im_end
        tok_plain.append(build_chat_ids_for_kv(tmpl, q_ids, r_ids, None, False, nt_ids))
        tok_card.append(build_chat_ids_for_kv(tmpl, q_ids, r_ids, card_ids, False, nt_ids))

    opt = torch.optim.AdamW([kv], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    # NOTE: Never enable gradient_checkpointing with past_key_values (Transformers 5.x sets past_key_values=None!)
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    rng = random.Random(seed)
    num_mb = max(1, batch_size // micro_batch)
    lr_min = lr_max * 0.1

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        batch = []
        for _ in range(batch_size):
            idx = rng.randrange(len(tok_plain))
            batch.append(tok_card[idx] if rng.random() < card_prob else tok_plain[idx])
        batch.sort(key=lambda x: len(x[0]))
        sl = 0.0
        for mb_i in range(0, batch_size, micro_batch):
            sub = batch[mb_i : mb_i + micro_batch]
            B = len(sub)
            ml = max(len(x[0]) for x in sub)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            sm = torch.zeros((B, ml), dtype=torch.long, device=device)
            lb = torch.full((B, ml), -100, dtype=torch.long, device=device)
            for i, (fids, lvals) in enumerate(sub):
                L = len(fids)
                inp[i, :L] = torch.tensor(fids, dtype=torch.long, device=device)
                sm[i, :L] = 1
                lb[i, :L] = torch.tensor(lvals, dtype=torch.long, device=device)
            out = forward_with_kv_prefix(model, inp, sm, [kv])
            loss = length_normalized_nll_loss(out.logits, lb)
            sl += float(loss.item())
            (loss / num_mb).backward()
            del inp, sm, lb, out
        torch.nn.utils.clip_grad_norm_([kv], 1.0)
        opt.step()
        if step in (1, 40, num_updates):
            print(f"  [{tag:24s}] step {step:2d}/{num_updates} | nll={sl/num_mb:.4f} | t={time.time()-t0:.1f}s", flush=True)

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    delta_rms = float((kv.detach() - init_kv).pow(2).mean().sqrt().item())
    return kv.detach().clone(), {
        "tag": tag, "num_kv_tokens": num_kv_tokens, "card_prob": card_prob,
        "delta_rms": round(delta_rms, 4), "train_sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 2. Long-Context Prefix-Randomized Private-Doc KV-PD Trainer (Limitation 4)
# ---------------------------------------------------------------------------

def train_kv_prefix_doc_longctx_rand(
    model, tokenizer, tmpl: ChatTemplateTokens,
    train_items: List[Dict[str, Any]],
    doc_text: str,
    prose_stream: List[int],
    num_kv_tokens: int = 32,
    num_updates: int = 100,
    batch_size: int = 8,
    lr_max: float = 0.025,
    prefix_lengths: Tuple[int, ...] = (0, 256, 512, 1024, 2048),
    seed: int = 42,
    tag: str = "KVPD_Doc_LongCtxRand",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Train private-doc KV-PD (L_kv=32) while inserting random unrelated WikiText/archive prefixes
    of length L_pre in {0, 256, 512, 1024, 2048} between the KV-PD prefix and the user query.
    Uses response-only lm_head projection to keep 2048-token prefix training fast and low-VRAM.
    """
    t0 = time.time()
    device = next(model.parameters()).device
    nt_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    doc_ids = tokenizer.encode(doc_text, add_special_tokens=False)
    hdr_ids = tokenizer.encode("[Background Workspace Reference Archive — Unrelated to New Request]\n", add_special_tokens=False)
    ftr_ids = tokenizer.encode("\n[End of Background Archive. Independently follow every instruction in the user prompt below.]\n\n", add_special_tokens=False)
    kv = init_kv_prefix_from_tokens(model, doc_ids, num_kv_tokens=num_kv_tokens)
    init_kv = kv.detach().clone()

    qa_pairs = [
        (tokenizer.encode(it["question"], add_special_tokens=False),
         tokenizer.encode(it["gold_answer"], add_special_tokens=False) + tmpl.im_end)
        for it in train_items
    ]

    opt = torch.optim.AdamW([kv], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    # NOTE: Never enable gradient_checkpointing with past_key_values (Transformers 5.x sets past_key_values=None!)
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    rng = random.Random(seed)
    lr_min = lr_max * 0.1
    nll_hist = {}
    lm_head = model.get_output_embeddings()
    prefix_weights = [0.20, 0.15, 0.20, 0.25, 0.20] if prefix_lengths == (0, 256, 512, 1024, 2048) else None

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        tot_l = 0.0
        for _ in range(batch_size):
            q_ids, r_ids = qa_pairs[rng.randrange(len(qa_pairs))]
            L_pre = rng.choices(prefix_lengths, weights=prefix_weights)[0]
            if L_pre > 0:
                max_s = max(1, len(prose_stream) - L_pre - 1)
                st = rng.randrange(max_s)
                rag_ids = hdr_ids + prose_stream[st : st + L_pre] + ftr_ids
            else:
                rag_ids = None
            ids, lbl, _ = build_longctx_ids_for_kv(
                tmpl, q_ids, r_ids, sys_text_ids=None, history_turns_ids=None,
                rag_ids=rag_ids, enable_thinking=False, no_think_ids=nt_ids,
            )
            bi = torch.tensor([ids], dtype=torch.long, device=device)
            bm = torch.ones_like(bi)
            lb = torch.tensor(lbl, dtype=torch.long, device=device)
            # Explicit 4D additive causal mask + cache_position with response-only lm_head projection
            h_out = forward_backbone_with_kv_prefix(model, bi, bm, [kv])[0]
            shift_h = h_out[:-1]
            shift_lbl = lb[1:]
            mask = shift_lbl != -100
            resp_logits = lm_head(shift_h[mask]).float()
            loss = F.cross_entropy(resp_logits, shift_lbl[mask], reduction="mean")
            (loss / batch_size).backward()
            tot_l += float(loss.item()) / batch_size
            del bi, bm, lb, h_out, resp_logits, loss
        torch.nn.utils.clip_grad_norm_([kv], 1.0)
        opt.step()
        if step in (1, 25, 50, 75, num_updates):
            nll_hist[str(step)] = round(tot_l, 4)
            print(f"  [{tag:24s}] step {step:3d}/{num_updates} | nll={tot_l:.4f} | t={time.time()-t0:.1f}s", flush=True)

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    delta_rms = float((kv.detach() - init_kv).pow(2).mean().sqrt().item())
    return kv.detach().clone(), {
        "tag": tag, "num_kv_tokens": num_kv_tokens, "num_updates": num_updates,
        "prefix_lengths": list(prefix_lengths), "delta_rms": round(delta_rms, 4),
        "train_sec": round(time.time() - t0, 1), "nll_hist": nll_hist,
    }


# ---------------------------------------------------------------------------
# 3. Auto-Routed 5-Domain Evaluator (Tracks Accuracy, Tokens, Latency)
# ---------------------------------------------------------------------------

def eval_5domain_auto_routed_strategy(
    model, tokenizer, tmpl, datasets, router: ZeroOracleDomainRouter,
    kv_lib: Dict[str, torch.Tensor],
    strategy: str,  # micro_rag_only | kv_only | kv_microrag_simul | kv_microrag_intent | fulldoc_nothink | fulldoc_think
    tag: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    enable_thinking = (strategy == "fulldoc_think")
    max_new = 768 if enable_thinking else 384

    per_dom: Dict[str, Any] = {}
    tot_prompt_toks = 0
    tot_queries = 0
    tot_gen_sec = 0.0

    for dom in DOM5:
        d = datasets[dom]
        dom_res = {}
        for split_name, items in [("rules", d["test_rules"]), ("facts", d["test_facts"])]:
            routes = [router.route(x["question"]) for x in items]
            by_key: Dict[Tuple[Optional[str], str], List[int]] = {}
            for i, ((rd, _), it) in enumerate(zip(routes, items)):
                is_rule_q = is_rule_question(it["question"])
                if strategy == "micro_rag_only":
                    smode = "card"
                elif strategy == "kv_only":
                    smode = "kv"
                elif strategy == "kv_microrag_simul":
                    smode = "both"
                elif strategy == "kv_microrag_intent":
                    smode = "kv" if is_rule_q else "card"
                else:
                    smode = "fulldoc"
                by_key.setdefault((rd, smode), []).append(i)

            preds = [""] * len(items)
            for (rd, smode), idxs in by_key.items():
                qs = [items[i]["question"] for i in idxs]
                t_g = time.time()
                if rd is None:
                    sys_l = [""] * len(idxs)
                    outs = gen_unified(model, tokenizer, tmpl, qs, "sp", [], sys_l, 24, max_new, enable_thinking)
                    kv_extra = 0
                elif smode == "kv":
                    sys_l = [""] * len(idxs)
                    outs = gen_unified(model, tokenizer, tmpl, qs, "kv", [kv_lib[rd]], sys_l, 24, max_new, False)
                    kv_extra = int(kv_lib[rd].size(2))
                elif smode == "card":
                    sys_l = [MICRO_RAG_CARDS[rd]] * len(idxs)
                    outs = gen_unified(model, tokenizer, tmpl, qs, "sp", [], sys_l, 24, 256, False)
                    kv_extra = 0
                elif smode == "both":
                    sys_l = [MICRO_RAG_CARDS[rd]] * len(idxs)
                    outs = gen_unified(model, tokenizer, tmpl, qs, "kv", [kv_lib[rd]], sys_l, 24, max_new, False)
                    kv_extra = int(kv_lib[rd].size(2))
                else:  # fulldoc
                    sys_l = [ALL_5_DOCS[rd]] * len(idxs)
                    outs = gen_unified(model, tokenizer, tmpl, qs, "sp", [], sys_l, 12 if enable_thinking else 24, max_new, enable_thinking)
                    kv_extra = 0
                tot_gen_sec += (time.time() - t_g)
                for q, stxt in zip(qs, sys_l):
                    tot_prompt_toks += len(tokenizer.encode(q, add_special_tokens=False)) + (len(tokenizer.encode(stxt, add_special_tokens=False)) if stxt else 0) + kv_extra
                    tot_queries += 1
                for i, o in zip(idxs, outs):
                    preds[i] = o
            ok = sum(int(grade_extended_response(o, it)) for o, it in zip(preds, items))
            dom_res[split_name] = round(100.0 * ok / len(items), 2)
        per_dom[dom] = dom_res

    # OOD 24 queries through the exact same strategy!
    ood_routes = [router.route(q) for q, _ in OOD_24_QUESTIONS]
    ood_ok = 0
    for (q, kws), (rd, _) in zip(OOD_24_QUESTIONS, ood_routes):
        if rd is None:
            out = gen_unified(model, tokenizer, tmpl, [q], "sp", [], [""], 1, 128, False)[0]
        elif strategy == "micro_rag_only" or (strategy == "kv_microrag_intent" and not is_rule_question(q)):
            out = gen_unified(model, tokenizer, tmpl, [q], "sp", [], [MICRO_RAG_CARDS[rd]], 1, 128, False)[0]
        elif strategy in ("kv_only", "kv_microrag_intent"):
            out = gen_unified(model, tokenizer, tmpl, [q], "kv", [kv_lib[rd]], [""], 1, 128, False)[0]
        elif strategy == "kv_microrag_simul":
            out = gen_unified(model, tokenizer, tmpl, [q], "kv", [kv_lib[rd]], [MICRO_RAG_CARDS[rd]], 1, 128, False)[0]
        else:
            out = gen_unified(model, tokenizer, tmpl, [q], "sp", [], [ALL_5_DOCS[rd]], 1, 128, False)[0]
        ood_ok += int(grade_ood_response(out, kws))

    mean_r = round(sum(per_dom[d]["rules"] for d in DOM5) / 5.0, 2)
    mean_f = round(sum(per_dom[d]["facts"] for d in DOM5) / 5.0, 2)
    ood_acc = round(100.0 * ood_ok / len(OOD_24_QUESTIONS), 2)
    res = {
        "domains": per_dom,
        "mean_rules": mean_r,
        "mean_facts": mean_f,
        "ood": ood_acc,
        "mean_prompt_tokens": round(tot_prompt_toks / max(1, tot_queries), 1),
        "gen_wall_sec": round(tot_gen_sec, 1),
        "ms_per_query": round(1000.0 * tot_gen_sec / max(1, tot_queries), 1),
        "total_sec": round(time.time() - t0, 1),
    }
    print(
        f"  [{tag:36s}] MeanRules={mean_r:5.2f}% | MeanFacts={mean_f:5.2f}% | OOD={ood_acc:5.2f}% | "
        f"AvgTok={res['mean_prompt_tokens']:5.1f} | {res['ms_per_query']:6.1f} ms/q",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 4. Long-Context HeliosPay v4.2 Evaluator (Snippet, Card, FullDoc @ PreQuery / Start)
# ---------------------------------------------------------------------------

def eval_doc36_longctx_flexible(
    model, tokenizer, tmpl, ctx_bundle, rules24, facts12,
    kv_list: List[torch.Tensor],
    inject_mode: str = "none",   # none | snippet_facts | snippet_all | card_all | fulldoc_start | fulldoc_prequery
    enable_thinking: bool = False,
    tag: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    L = ctx_bundle["target_len"]
    items = list(rules24) + list(facts12)
    qs = [x["question"] for x in items]
    vram_gb = (total_device_memory(resolve_device()) or 40_000_000_000) / 1e9
    if vram_gb < 30.0:
        bs = 9 if L == 0 else (4 if L <= 2048 else 2)
    else:
        bs = 18 if (L <= 1024 and not enable_thinking) else (9 if not enable_thinking else 6)
    max_new = 768 if enable_thinking else 320

    mod_bundle = dict(ctx_bundle)
    prefixes: Optional[List[str]] = None
    card_prefix = "[Retrieved Policy Key Constants]\n" + MICRO_RAG_CARDS["A_heliospay"] + "\n\n"
    full_prefix = "Use the following internal specification strictly to answer every question accurately:\n\n" + DOC_A_TEXT + "\n\n"

    if inject_mode == "snippet_facts":
        prefixes = [retrieve_micro_rag_snippet(q) if i >= len(rules24) else "" for i, q in enumerate(qs)]
    elif inject_mode == "snippet_all":
        prefixes = [retrieve_micro_rag_snippet(q) for q in qs]
    elif inject_mode == "card_all":
        prefixes = [card_prefix] * len(qs)
    elif inject_mode == "fulldoc_prequery":
        prefixes = [full_prefix] * len(qs)
    elif inject_mode == "fulldoc_start":
        doc_ids = tokenizer.encode(full_prefix, add_special_tokens=False)
        mod_bundle["sys_text_ids"] = doc_ids if ctx_bundle["sys_text_ids"] is None else (doc_ids + list(ctx_bundle["sys_text_ids"]))

    # Measure mean injected text tokens
    if inject_mode == "fulldoc_start":
        inj_tok = len(tokenizer.encode(full_prefix, add_special_tokens=False))
    elif prefixes is not None:
        inj_tok = round(sum(len(tokenizer.encode(p, add_special_tokens=False)) for p in prefixes) / len(prefixes), 1)
    else:
        inj_tok = 0.0

    outs = batch_generate_kv_longctx(
        model, tokenizer, tmpl, qs, kv_list, mod_bundle,
        batch_size=bs, max_new_tokens=max_new, temperature=0.0,
        enable_thinking=enable_thinking, micro_rag_prefixes=prefixes,
    )
    r_ok = sum(int(grade_domain_response(r, it)) for r, it in zip(outs[:len(rules24)], rules24))
    f_ok = sum(int(grade_domain_response(r, it)) for r, it in zip(outs[len(rules24):], facts12))
    tot = r_ok + f_ok
    res = {
        "rule_acc": round(100.0 * r_ok / len(rules24), 2),
        "fact_acc": round(100.0 * f_ok / len(facts12), 2),
        "overall_acc": round(100.0 * tot / len(items), 2),
        "n_rule": r_ok, "n_fact": f_ok, "n_total": len(items),
        "injected_text_tokens": inj_tok,
        "kv_tokens": sum(int(k.size(2)) for k in kv_list),
        "eval_sec": round(time.time() - t0, 1),
    }
    print(
        f"  [Doc36 L={L:4d} | {tag:34s}] overall={res['overall_acc']:5.2f}% | "
        f"rules={res['rule_acc']:5.1f}% ({r_ok:2d}/24) | facts={res['fact_acc']:5.1f}% ({f_ok:2d}/12) | "
        f"inj_tok={inj_tok:5.1f} | t={res['eval_sec']}s",
        flush=True,
    )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    runtime = asdict(runtime_info(device))
    model_id = model_reference(MODEL_ID)
    results = None
    if RESULT_PATH.exists():
        with RESULT_PATH.open(encoding="utf-8") as f:
            results = json.load(f)
        meta = results.get("meta", {})
        if meta.get("model") != model_id or meta.get("runtime") != runtime:
            raise ValueError(
                f"Cannot resume {RESULT_PATH}: saved model or runtime differs from this run or is missing. "
                "Set CRSP_OUTPUT_DIR to a separate output directory."
            )
        print(f"  [Resume] Loaded existing results from {RESULT_PATH} (Part A keys: {len(results.get('partA_5domain_ablation', {}))})", flush=True)

    t_start = time.time()
    print("=" * 92, flush=True)
    print("Suite 11 (exp13): Complete Micro-RAG 2x2 Ablation, Full-Doc RAG & Long-Ctx Doc KV-PD", flush=True)
    print("=" * 92, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tmpl = get_qwen_template_tokens(tokenizer)
    datasets = build_all_5_datasets(seed=42)
    dom_a = build_domain_datasets(seed=42)["A_heliospay"]

    model = load_model_on_device(AutoModelForCausalLM, MODEL_ID, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # Token count audit of all 5 documents vs Micro-RAG cards
    token_stats = {}
    for d in DOM5:
        full_t = len(tokenizer.encode(ALL_5_DOCS[d], add_special_tokens=False))
        card_t = len(tokenizer.encode(MICRO_RAG_CARDS[d], add_special_tokens=False))
        token_stats[d] = {"full_doc_tokens": full_t, "micro_rag_card_tokens": card_t, "card_pct_of_full": round(100.0 * card_t / full_t, 1)}
    print("  [Token Audit]", json.dumps(token_stats), flush=True)

    if results is None:
        results = {
            "meta": {
                "model": model_id,
                "gpu": runtime["device_name"],
                "vram_gb": round(total_device_memory(device) / 1e9, 1),
                "runtime": runtime,
                "token_stats": token_stats,
            },
            "partA_5domain_ablation": {},
            "partB_granularity_helios": {},
            "partC_longctx_doc36": {},
            "training": {},
        }
        save_results(results)

    # ------------------------------------------------------------------
    # PART A: Complete 5-Domain 2x2 Micro-RAG & Full-Doc RAG Ablation
    # ------------------------------------------------------------------
    if len(results.get("partA_5domain_ablation", {})) >= 7:
        print("\n--- PART A: Already completed in checkpoint; skipping straight to Part B & C! ---", flush=True)
    else:
        print("\n--- PART A: 5-Domain Auto-Routed 2x2 Micro-RAG & Full-Doc RAG Ablation ---", flush=True)
        router = ZeroOracleDomainRouter(model, tokenizer, DOMAIN_DESCRIPTORS, ood_threshold=0.22)

        kv_std: Dict[str, torch.Tensor] = {}
        kv_ca: Dict[str, torch.Tensor] = {}
        for idx, dom in enumerate(DOM5):
            kv_std[dom], m1 = train_kv_prefix_doc(
                model, tokenizer, tmpl, datasets[dom]["train"], ALL_5_DOCS[dom],
                num_kv_tokens=16, num_updates=80, batch_size=16, micro_batch=4,
                optimizer_type="adamw", lr_max=0.03, seed=42 + idx, tag=f"KV_Std_{dom[:1]}",
            )
            results["training"][f"KV_Std_{dom[:1]}"] = m1
            kv_ca[dom], m2 = train_kv_prefix_doc_card_aware(
                model, tokenizer, tmpl, datasets[dom]["train"], ALL_5_DOCS[dom], MICRO_RAG_CARDS[dom],
                num_kv_tokens=16, num_updates=80, batch_size=16, micro_batch=4,
                lr_max=0.03, card_prob=0.50, seed=42 + idx, tag=f"KV_CardAware_{dom[:1]}",
            )
            results["training"][f"KV_CardAware_{dom[:1]}"] = m2
        save_results(results)

        results["partA_5domain_ablation"]["auto_micro_rag_only"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "micro_rag_only", "AutoRouter + Micro-RAG Only"
        )
        results["partA_5domain_ablation"]["auto_kv_only"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "kv_only", "AutoRouter + KV-PD Only"
        )
        results["partA_5domain_ablation"]["auto_kv_microrag_simul"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "kv_microrag_simul", "AutoRouter + KV-PD + MicroRAG (Simul)"
        )
        results["partA_5domain_ablation"]["auto_kv_cardaware_microrag_simul"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_ca, "kv_microrag_simul", "AutoRouter + CardAware KV + MicroRAG"
        )
        results["partA_5domain_ablation"]["auto_kv_microrag_intent_split"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "kv_microrag_intent", "AutoRouter + KV + MicroRAG (IntentSplit)"
        )
        results["partA_5domain_ablation"]["auto_fulldoc_rag_nothink"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "fulldoc_nothink", "AutoRouter + Full-Doc RAG (No-Think)"
        )
        results["partA_5domain_ablation"]["auto_fulldoc_rag_think"] = eval_5domain_auto_routed_strategy(
            model, tokenizer, tmpl, datasets, router, kv_std, "fulldoc_think", "AutoRouter + Full-Doc RAG (Thinking)"
        )
        save_results(results)

    # ------------------------------------------------------------------
    # PART B & C: Long-Context (0 / 1024 / 2048 / 4096) Table 15 Completion
    #             + Granularity Study + Prefix-Randomized KV-PD (L_kv=32)
    # ------------------------------------------------------------------
    print("\n--- PART B & C: Long-Context Private-Doc Micro-RAG, Full-Doc & Prefix-Randomized KV-PD ---", flush=True)
    ctx_bundles = build_long_context_bundles(tokenizer, tmpl, [0, 1024, 2048, 4096])
    prose_stream = load_nonrepeating_prose_stream(tokenizer, min_tokens=14000)

    kv_a32_short, m_s32 = train_kv_prefix_doc(
        model, tokenizer, tmpl, dom_a["train"], DOC_A_TEXT,
        num_kv_tokens=32, num_updates=90, batch_size=16, micro_batch=4,
        optimizer_type="adamw", lr_max=0.025, seed=42, tag="KVPD_A_L32_Short",
    )
    results["training"]["KVPD_A_L32_Short"] = m_s32

    kv_a32_longrand, m_l32 = train_kv_prefix_doc_longctx_rand(
        model, tokenizer, tmpl, dom_a["train"], DOC_A_TEXT, prose_stream,
        num_kv_tokens=32, num_updates=100, batch_size=8, lr_max=0.025,
        prefix_lengths=(0, 256, 512, 1024, 2048), seed=42, tag="KVPD_A_L32_LongRand",
    )
    results["training"]["KVPD_A_L32_LongRand"] = m_l32
    save_results(results)

    rules24, facts12 = dom_a["test_rules"], dom_a["test_facts"]

    # Granularity & Placement sweep at L=0 and L=4096
    for L in (0, 4096):
        g_res = {
            "MicroRAG_Snippet_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "snippet_all", False, "MicroRAG_Snippet_Only"),
            "MicroRAG_Card_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "card_all", False, "MicroRAG_Card_Only"),
            "FullManual_Start_NoThink": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "fulldoc_start", False, "FullManual_Start_NoThink"),
            "FullManual_PreQuery_NoThink": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "fulldoc_prequery", False, "FullManual_PreQuery_NoThink"),
            "FullManual_PreQuery_Think": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "fulldoc_prequery", True, "FullManual_PreQuery_Think"),
        }
        results["partB_granularity_helios"][str(L)] = g_res
        save_results(results)

    # Full 0 -> 1024 -> 2048 -> 4096 Table 15 sweep
    for L in (0, 1024, 2048, 4096):
        c_res = {
            "MicroRAG_Snippet_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "snippet_facts", False, "MicroRAG_Snippet_Only"),
            "MicroRAG_Card_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "card_all", False, "MicroRAG_Card_Only"),
            "FullManual_PreQuery_NoThink": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [], "fulldoc_prequery", False, "FullManual_PreQuery"),
            "KVPD_L32_Short_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [kv_a32_short], "none", False, "KVPD_L32_Short_Only"),
            "KVPD_L32_LongRand_Only": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [kv_a32_longrand], "none", False, "KVPD_L32_LongRand_Only"),
            "KVPD_L32_LongRand_MicroRAG": eval_doc36_longctx_flexible(model, tokenizer, tmpl, ctx_bundles[L], rules24, facts12, [kv_a32_longrand], "snippet_facts", False, "KVPD_L32_LongRand+MicroRAG"),
        }
        results["partC_longctx_doc36"][str(L)] = c_res
        save_results(results)

    results["total_elapsed_sec"] = round(time.time() - t_start, 1)
    save_results(results)
    print(f"\n=== Suite 11 (exp13) COMPLETE in {results['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
