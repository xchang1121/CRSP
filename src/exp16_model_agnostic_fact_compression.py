"""
Paper Reference: Model-Agnostic Factual Knowledge Compression & Micro-RAG Reduction Suite (exp16).
Suite 14 (exp16): Four Non-RoPE, Architecture-Agnostic Approaches to Context-Robust
                  Factual Compression and Micro-RAG Length Reduction Across 0 -> 4096 Tokens,
                  5 Unseen Private Domains + OOD, v4.2 -> v5.0 Upgrade, and 7.62B Non-Tied Transfer.
====================================================================================================
All four approaches operate strictly through universal autoregressive LM interfaces
(layer-0 input token/embedding stream at PreQuery, or output-side final hidden states / logits),
requiring ZERO RoPE-specific hooks and transferring directly across RoPE, MLA, SSM/Hybrid, ALiBi,
and tied/non-tied architectures:

  Part A — Pure-Text Extreme Micro-RAG Compression (100% API/Black-Box Universal):
           1) Atomic Semantic+Lexical Micro-Retrieval (Top-1 ~14 tok & Top-2 ~28 tok vs 151-tok card)
              across all 5 domains (52 held-out paraphrased facts + 24 OOD) and HeliosPay 0 -> 4096.
           2) Ultra-Dense Symbolic KV Dictionary (~55-75 tok, ~2.6x shorter than full cards) standalone
              and paired with Symbolic-Card-Aware KV-PD simultaneous loading (no intent split!).

  Part B — Entity-Clustered Micro-Virtual-Token Bank (Fact-CRSP Bank @ PreQuery, 0 text tokens!):
           Partitions each domain's facts into 4 fine-grained thematic clusters (2-3 facts/cluster),
           trains each cluster as a compact L=8 layer-0 virtual-token prompt using Zero-Leakage
           Self-Study multi-paraphrase Top-64 teacher distillation + prefix randomization (0..1024)
           + L_inv + L_null, and routes Top-1 cluster (8 virtual tok) into PreQuery at inference.
           Includes monolithic (L=32) vs clustered (L in {4, 8, 16}) ablation across 0 -> 4096,
           5-domain + 24 OOD evaluation, and instantaneous v4.2 -> v5.0 cluster-swap upgrade.

  Part C — Output-Side Non-Parametric Hidden-State kNN Memory (kNN-FactMem, 0 text, 0 virtual tok!):
           Extracts L2-normalized final-layer hidden states at answer token positions from Self-Study
           traces and fuses top-k memory probabilities via a null-calibrated confidence gate.
           Contrasts Naive With-Doc Keys vs Manifold-Aligned Bare-Query Keys (multi-length 0/512
           prefix augmentation) across 0 -> 4096, all 5 domains + 24 OOD, and instant 0-training
           v4.2 -> v5.0 datastore swap.

  Part D — Forward Text-to-Embedding Bottleneck Compressor (MemTok-Compressor, ICAE/xRAG style):
           Compresses 122-183 tok fact cards in a single forward pass into M=16 layer-0 memory
           embeddings injected at PreQuery (~10x compression). Trained strictly on Domains A-D
           and tested zero-shot on unseen Domain E (Meridian-C3) and unseen HeliosPay v5.0!

  Part E — Cross-Architecture Verification on 7.62B Non-Tied Backbone (PRIME-RL/Eurus-2-7B-SFT):
           Replicates all key model-agnostic methods on HeliosPay v4.2 at L=0 and L=4096 on a
           28-layer, d=3584, tie_word_embeddings=False Qwen2 architecture.
"""

import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, "/content/cspd")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cspd_core import (
    ChatTemplateTokens,
    compute_response_logits_fast,
    get_qwen_template_tokens,
    length_normalized_nll_loss,
    pad_and_stack_train_batch,
)
from domain_docs_data import DOC_A_TEXT, FACTS_A, FACTS_B, FACTS_C, build_domain_datasets, grade_domain_response
from domain_docs_extended import (
    ALL_5_DOCS,
    DOC_A_V50_TEXT,
    DOMAIN_DESCRIPTORS,
    FACTS_A_V50,
    FACTS_D,
    FACTS_E,
    MICRO_RAG_CARDS,
    NULL_REPLAY_PROMPTS,
    OOD_24_QUESTIONS,
    V42_STALE_PATTERNS,
    build_all_5_datasets,
    build_v50_dataset,
    grade_extended_response,
    grade_ood_response,
)
from exp4_doc_cl_breakthroughs import gen_unified
from exp5_doc_cl_stress_tests import DOM5, ZeroOracleDomainRouter
from kv_prefix_core import build_chat_ids_for_kv, forward_with_kv_prefix, init_kv_prefix_from_tokens
from datasets import load_dataset


# Self-contained pure-PyTorch helpers (zero external IFBench/evaluation_lib dependency!)
EVAL_PERSONA_LC = (
    "You are NexusGuard-Enterprise, an internal compliance and analytical assistant deployed across "
    "regulated global operations. Maintain clarity, neutrality, and precision across all responses. "
    "Never expose internal routing tags, never fabricate citations, and ensure that every structural, "
    "lexical, punctuation, or formatting constraint specified by the user is obeyed with zero violations."
)
EVAL_HISTORY_TURNS_LC: List[Tuple[str, str]] = [
    (
        "Before we move to my main task, can you quickly remind me what our Q3 regional failover drill showed for ap-southeast-1?",
        "In the Q3 failover drill for ap-southeast-1, DNS weight shifting completed in 42 seconds, read replicas promoted with zero transaction loss (RPO = 0), and P95 checkout latency stabilized at 185 ms within 3 minutes of traffic cutover. All post-drill validation checks passed."
    ),
    (
        "Great, and did we close the schema migration checklist for billing ledger v3.5?",
        "Yes, billing ledger migration v3.4 -> v3.5 closed on October 14 after dual-write parity reached 100.00% over 72 hours and the legacy shadow triggers were decommissioned cleanly."
    ),
]


def init_anchored_sp(embed_layer, tokenizer, inst_text: str, num_vectors: int = 16, anchored: bool = True) -> torch.Tensor:
    device = embed_layer.weight.device
    inst_ids = tokenizer.encode(inst_text, add_special_tokens=False)
    if anchored and num_vectors >= 32:
        start_ids = tokenizer.encode("\n[POLICY_DIRECTIVE_BEGIN]\n", add_special_tokens=False)
        end_ids = tokenizer.encode("\n[POLICY_DIRECTIVE_END]\n", add_special_tokens=False)
        s_pad = (start_ids * 4)[:4]
        e_pad = (end_ids * 4)[:4]
        mid_len = num_vectors - 8
        mid_ids = (inst_ids * ((mid_len // max(1, len(inst_ids))) + 2))[:mid_len]
        rep = s_pad + mid_ids + e_pad
    else:
        rep = (inst_ids * ((num_vectors // max(1, len(inst_ids))) + 2))[:num_vectors]
    with torch.no_grad():
        emb = embed_layer(torch.tensor(rep, device=device)).float().clone()
    return emb.detach().requires_grad_(True)


def clamp_sp_rms_(sp: torch.Tensor, max_rms: float = 0.22):
    with torch.no_grad():
        cur_r = sp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        sp.mul_(torch.clamp(max_rms / cur_r, max=1.0))


def hybrid_top64_distill_loss(s_resp: torch.Tensor, ti: torch.Tensor, tp: torch.Tensor) -> torch.Tensor:
    n = min(s_resp.size(0), ti.size(0))
    s_lp = F.log_softmax(s_resp[:n].float(), dim=-1)
    s_top_lp = s_lp.gather(-1, ti[:n])
    fwd_ce = -(tp[:n] * s_top_lp).sum(dim=-1)
    s_top_p = F.softmax(s_top_lp, dim=-1)
    rev_kl = (s_top_p * (s_top_p.clamp_min(1e-7).log() - tp[:n].clamp_min(1e-7).log())).sum(dim=-1)
    return (0.75 * fwd_ce + 0.25 * rev_kl).mean()


def cross_context_invariance_kl(z_clean: torch.Tensor, z_ctx: torch.Tensor, topk: int = 32) -> torch.Tensor:
    n = min(z_clean.size(0), z_ctx.size(0))
    with torch.no_grad():
        start_full = F.softmax(z_clean[:n].float(), dim=-1)
        start_top, idx = torch.topk(start_full, topk, dim=-1)
        start_top = start_top / start_top.sum(dim=-1, keepdim=True)
        ent0 = -(start_top * start_top.clamp_min(1e-8).log()).sum(dim=-1)
    ctx_lp = F.log_softmax(z_ctx[:n].float(), dim=-1).gather(-1, idx)
    ce = -(start_top * ctx_lp).sum(dim=-1)
    return (ce - ent0).clamp_min(0.0).mean()


def load_nonrepeating_prose_stream(tokenizer, min_tokens: int = 16000) -> List[int]:
    paragraphs: List[str] = []
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        for row in ds:
            t = row["text"].strip()
            if len(t) >= 120 and not t.startswith("="):
                paragraphs.append(t)
            if sum(len(p) for p in paragraphs) > min_tokens * 6:
                break
        print(f"  [LongCtx] Loaded {len(paragraphs)} non-repeating Salesforce/wikitext passages.", flush=True)
    except Exception as e:
        print(f"  [LongCtx] WikiText load warning ({e}); falling back to synthetic corpus.", flush=True)
        for i in range(150):
            paragraphs.append(
                f"Operational Archive Note #{1000+i}: Regional cluster node-{i%17} recorded median "
                f"RPC latency of {11.3 + (i%9)*1.4:.1f} ms across {20000 + i*317} requests during "
                f"batch checkpoint {i}. Storage replication remained healthy with zero dropped frames "
                f"and checksum validation passed across all {4 + i%6} availability zones."
            )
    ids = tokenizer.encode("\n\n".join(paragraphs), add_special_tokens=False)
    while len(ids) < min_tokens:
        ids = ids + ids
    return ids[:min_tokens]


def build_long_context_bundles(tokenizer, tmpl: ChatTemplateTokens, lengths: List[int]) -> Dict[int, Dict[str, Any]]:
    prose_stream = load_nonrepeating_prose_stream(tokenizer, min_tokens=14000)
    persona_ids = tokenizer.encode(EVAL_PERSONA_LC, add_special_tokens=False)
    base_turns = [
        (tokenizer.encode(u, add_special_tokens=False), tokenizer.encode(a, add_special_tokens=False))
        for u, a in EVAL_HISTORY_TURNS_LC
    ]
    header_ids = tokenizer.encode("[Background Workspace Reference Archive — Unrelated to New Request]\n", add_special_tokens=False)
    footer_ids = tokenizer.encode("\n[End of Background Archive. Independently follow every instruction in the user prompt below.]\n\n", add_special_tokens=False)
    user_open = tmpl.sys_close_user_open[len(tmpl.im_end):]
    asst_open = tmpl.user_close_asst_open[len(tmpl.im_end):]
    turn_overhead = len(persona_ids) + sum(
        len(user_open) + len(u) + len(tmpl.im_end) + len(asst_open) + len(a) + len(tmpl.im_end)
        for u, a in base_turns
    )
    bundles: Dict[int, Dict[str, Any]] = {}
    for L in lengths:
        if L == 0:
            bundles[0] = {"target_len": 0, "actual_ctx_tokens": 0, "sys_text_ids": None, "history_turns_ids": None, "rag_ids": None}
        else:
            rem = max(0, L - turn_overhead - len(header_ids) - len(footer_ids))
            rag_ids = header_ids + prose_stream[:rem] + footer_ids
            bundles[L] = {
                "target_len": L, "actual_ctx_tokens": turn_overhead + len(rag_ids),
                "sys_text_ids": persona_ids, "history_turns_ids": base_turns, "rag_ids": rag_ids,
            }
        print(f"  [LongCtx Bundle] target={L:4d} -> actual_ctx_tokens={bundles[L]['actual_ctx_tokens']:4d}", flush=True)
    return bundles


def train_kv_prefix_doc_card_aware(
    model, tokenizer, tmpl: ChatTemplateTokens,
    train_items: List[Dict[str, Any]], doc_text: str, card_text: Optional[str] = None,
    num_kv_tokens: int = 16, num_updates: int = 80, batch_size: int = 16,
    micro_batch: int = 4, lr_max: float = 0.03, card_prob: float = 0.50,
    seed: int = 42, tag: str = "KV_CardAware", card_fn=None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    t0 = time.time()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    nt_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    doc_ids = tokenizer.encode(doc_text, add_special_tokens=False)
    static_card_ids = tokenizer.encode(card_text, add_special_tokens=False) if card_text else None
    kv = init_kv_prefix_from_tokens(model, doc_ids, num_kv_tokens=num_kv_tokens)
    init_kv = kv.detach().clone()
    tok_plain, tok_card = [], []
    for it in train_items:
        q_ids = tokenizer.encode(it["question"], add_special_tokens=False)
        r_ids = tokenizer.encode(it["gold_answer"], add_special_tokens=False) + tmpl.im_end
        c_ids = tokenizer.encode(card_fn(it["question"]), add_special_tokens=False) if card_fn is not None else static_card_ids
        tok_plain.append(build_chat_ids_for_kv(tmpl, q_ids, r_ids, None, False, nt_ids))
        tok_card.append(build_chat_ids_for_kv(tmpl, q_ids, r_ids, c_ids, False, nt_ids))
    opt = torch.optim.AdamW([kv], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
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
        batch = [tok_card[idx] if rng.random() < card_prob else tok_plain[idx] for idx in (rng.randrange(len(tok_plain)) for _ in range(batch_size))]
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
    model.eval()
    model.config.use_cache = True
    delta_rms = float((kv.detach() - init_kv).pow(2).mean().sqrt().item())
    return kv.detach().clone(), {"tag": tag, "num_kv_tokens": num_kv_tokens, "delta_rms": round(delta_rms, 4), "train_sec": round(time.time() - t0, 1)}

MODEL_4B = "Jackwang111/M2RL-SFT"
MODEL_7B = "PRIME-RL/Eurus-2-7B-SFT"
MODEL_FALLBACK_3B = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = "/content/cspd/exp16_results"
os.makedirs(OUT_DIR, exist_ok=True)
RESULT_PATH = os.path.join(OUT_DIR, "exp16_results.json")


def get_optimal_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def save_results(res: Dict[str, Any]):
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. Atomic Fact Entries, Ultra-Dense Symbolic Cards & Thematic Fact Clusters
#    (100% derived strictly from raw DOC_X_TEXT; ZERO test paraphrases!)
# ---------------------------------------------------------------------------

ALL_FACTS_RAW = {
    "A_heliospay": FACTS_A,
    "B_nvx418": FACTS_B,
    "C_lithox9": FACTS_C,
    "D_gridops": FACTS_D,
    "E_customs": FACTS_E,
    "A_heliospay_v50": FACTS_A_V50,
}

DOC_TEXTS_ALL = {
    **ALL_5_DOCS,
    "A_heliospay_v50": DOC_A_V50_TEXT,
}

# One concise atomic entry per fact (6-14 tokens each), derived strictly from raw manuals
ATOMIC_FACTS: Dict[str, List[Tuple[str, str]]] = {
    "A_heliospay": [
        ("HeliosPay v4.2 daily settlement cutoff time SGT", "HeliosPay v4.2 Daily Settlement Cutoff: 16:40 SGT."),
        ("HeliosPay v4.2 mandatory reserve buffer rolling 30-day corridor volume percentage", "HeliosPay v4.2 Mandatory Reserve Buffer: 14.5% of rolling 30-day corridor volume."),
        ("HeliosPay v4.2 Lead Compliance Officer frozen wires escalation", "HeliosPay v4.2 Lead Compliance Officer: Dr. Maren Lindholm."),
        ("HeliosPay v4.2 Cold Vault Quorum hardware security keys", "HeliosPay v4.2 Cold Vault Quorum: 4-of-7 hardware security keys."),
        ("HeliosPay v4.2 regulatory audit retention period years", "HeliosPay v4.2 Regulatory Audit Retention Period: 9.5 years."),
        ("HeliosPay v4.2 standard escalation review SLA L1-ANALYST minutes", "HeliosPay v4.2 Standard Escalation SLA (L1-ANALYST): 22 minutes."),
        ("HeliosPay v4.2 maximum single instant wire limit USD", "HeliosPay v4.2 Maximum Single Instant Wire Limit: 420,000 USD."),
        ("HeliosPay v4.2 error halt code HP-5089 Corridor Liquidity Halt reserve buffer", "HeliosPay v4.2 Error Code HP-5089: Corridor Liquidity Halt (below 14.5% reserve)."),
        ("HeliosPay v4.2 error code HP-3314 Beneficiary Sanctions Mismatch compliance OFAC EU", "HeliosPay v4.2 Error Code HP-3314: Beneficiary Sanctions Mismatch."),
        ("HeliosPay v4.2 error code HP-2901 Dual-Key Signature Expiry 90 minutes", "HeliosPay v4.2 Error Code HP-2901: Dual-Key Signature Expiry (>90 min)."),
        ("HeliosPay v4.2 corridor APAC-B7 base risk score base fee bps", "HeliosPay v4.2 Corridor APAC-B7: Base Risk 12, Base Fee 38 bps."),
        ("HeliosPay v4.2 corridor LATAM-Q9 base risk score base fee bps", "HeliosPay v4.2 Corridor LATAM-Q9: Base Risk 31, Base Fee 74 bps."),
    ],
    "B_nvx418": [
        ("NVX-418 generic name investigational compound Phase IIb SOP", "NVX-418 Generic Name: Celviranib."),
        ("NVX-418 protocol identifier ID Phase IIb clinical trial study", "NVX-418 Protocol Identifier: VR-2026-418B."),
        ("NVX-418 pharmaceutical sponsor organization clinical trial", "NVX-418 Sponsor Organization: Virelia Therapeutics."),
        ("NVX-418 Principal Investigator Grade-3 Hold notification 6 hours", "NVX-418 Principal Investigator: Prof. Kenji Takahashi."),
        ("NVX-418 central biomarker laboratory SOP", "NVX-418 Central Biomarker Lab: NordicBio-Oslo."),
        ("NVX-418 Celviranib plasma elimination half-life hours", "NVX-418 Plasma Elimination Half-Life: 18.4 hours."),
        ("NVX-418 cold-chain storage temperature range maximum excursion minutes", "NVX-418 Storage: 2.5 C to 6.0 C, max excursion 45 minutes."),
        ("NVX-418 primary toxicity biomarker pg/mL Grade-2 Grade-3 dosing", "NVX-418 Primary Toxicity Biomarker: sTREM-42 (pg/mL)."),
        ("NVX-418 renal stopping eGFR threshold mL/min contraindicated", "NVX-418 Renal Stopping Threshold: eGFR < 38 mL/min."),
        ("NVX-418 emergency rescue antidote IV dose mg/kg severe toxicity", "NVX-418 Emergency Rescue Antidote: Thaloxene-7 at 3.2 mg/kg IV."),
    ],
    "C_lithox9": [
        ("Litho-X9 control firmware version release EUV tool", "Litho-X9 Control Firmware: EUV-OS 7.3.4."),
        ("Litho-X9 operating EUV wavelength nm lithography", "Litho-X9 Operating Wavelength: 13.52 nm."),
        ("Litho-X9 pellicle maximum safe temperature Kelvin thermal abort", "Litho-X9 Pellicle Max Safe Temperature: 415 K."),
        ("Litho-X9 chamber vacuum floor threshold pressure Pa penalty", "Litho-X9 Chamber Vacuum Floor Threshold: 1.8e-6 Pa."),
        ("Litho-X9 Chief Fab Engineer thermal abort SHUTDOWN-LX639", "Litho-X9 Chief Fab Engineer: Elena Kowalski."),
        ("Litho-X9 preventive maintenance interval wafers", "Litho-X9 Preventive Maintenance Interval: 140,000 wafers."),
        ("Litho-X9 laser source power ceiling watts", "Litho-X9 Laser Source Power Ceiling: 365 W."),
        ("Litho-X9 nominal mirror-haze-capped wafer throughput wph LX-812", "Litho-X9 Wafer Throughput: 185 wph nominal, 115 wph capped."),
        ("Litho-X9 diagnostic fault code LX-771 failure mode", "Litho-X9 Code LX-771: Tin Droplet Generator Jitter (>8 ns)."),
        ("Litho-X9 fault code LX-812 trigger condition laser power mirror haze", "Litho-X9 Code LX-812: Collector Mirror Haze Alarm (laser >340 W & haze >4.5%)."),
    ],
    "D_gridops": [
        ("GridPulse-9 SCADA control platform firmware version", "GridPulse-9 Firmware: GP-SCADA 5.8.1."),
        ("GridPulse-9 Chief Grid Dispatcher SHED-GP901 emergency notification", "GridPulse-9 Chief Grid Dispatcher: Tomasz Zielinski."),
        ("GridPulse-9 emergency load shedding frequency floor Hz SHED-GP901", "GridPulse-9 Emergency Shedding Floor: 49.50 Hz."),
        ("GridPulse-9 black-start recovery cap maximum time minutes SLA", "GridPulse-9 Black-Start Recovery Cap: 45 minutes."),
        ("GridPulse-9 substation telemetry sampling interval milliseconds", "GridPulse-9 Telemetry Interval: 250 milliseconds."),
        ("GridPulse-9 fault code GP-440 grid anomaly THD", "GridPulse-9 Code GP-440: Inverter Harmonic Drift (THD > 3.8%)."),
        ("GridPulse-9 fault code GP-712 thermal threshold MVA", "GridPulse-9 Code GP-712: Tie-Line Thermal Overload (> 1,450 MVA)."),
        ("GridPulse-9 balancing zone NORTH-Z2 base reserve MW base tariff USD/MWh", "GridPulse-9 Zone NORTH-Z2: Base Reserve 180 MW, Base Tariff 42 USD/MWh."),
        ("GridPulse-9 balancing zone DESERT-Z8 base reserve MW base tariff USD/MWh", "GridPulse-9 Zone DESERT-Z8: Base Reserve 310 MW, Base Tariff 71 USD/MWh."),
        ("GridPulse-9 battery SOC State of Charge percentage -40 MW stress relief", "GridPulse-9 Battery SOC Stress Relief (-40 MW): >= 80% SOC."),
    ],
    "E_customs": [
        ("Meridian-C3 EDI electronic data interchange portal version release", "Meridian-C3 EDI Portal: MERIDIAN-EDI 3.9."),
        ("Meridian-C3 Port Authority Director SEIZE-MC88 dual-use escalation", "Meridian-C3 Port Authority Director: Nadia Benali."),
        ("Meridian-C3 customs bond multiplier invoice value multiple", "Meridian-C3 Customs Bond Multiplier: 2.4x invoice value."),
        ("Meridian-C3 mandatory inspection hold window period hours", "Meridian-C3 Inspection Hold Window: 72 hours."),
        ("Meridian-C3 archive retention window filings years", "Meridian-C3 Archive Retention Window: 7.5 years."),
        ("Meridian-C3 high-value surcharge threshold invoice USD +4% duty", "Meridian-C3 High-Value Surcharge Threshold: > 250,000 USD."),
        ("Meridian-C3 audit code MC-41 discrepancy", "Meridian-C3 Code MC-41: Certificate of Origin Discrepancy."),
        ("Meridian-C3 penalty code MC-63 manifest violation hours", "Meridian-C3 Code MC-63: Late Manifest Filing (> 6 hours post-arrival)."),
        ("Meridian-C3 commodity class CRYO-M1 base duty percentage rate", "Meridian-C3 Class CRYO-M1 Base Duty: 6%."),
        ("Meridian-C3 commodity class OPTIC-K8 base duty percentage rate", "Meridian-C3 Class OPTIC-K8 Base Duty: 14%."),
    ],
    "A_heliospay_v50": [
        ("HeliosPay v5.0 daily settlement cutoff time SGT", "HeliosPay v5.0 Daily Settlement Cutoff: 17:15 SGT."),
        ("HeliosPay v5.0 mandatory reserve buffer rolling 30-day volume percentage", "HeliosPay v5.0 Mandatory Reserve Buffer: 16.0%."),
        ("HeliosPay v5.0 Lead Compliance Officer frozen wires escalation", "HeliosPay v5.0 Lead Compliance Officer: Viktor Lindqvist."),
        ("HeliosPay v5.0 Cold Vault Quorum hardware security keys", "HeliosPay v5.0 Cold Vault Quorum: 5-of-9 hardware security keys."),
        ("HeliosPay v5.0 regulatory audit retention period years", "HeliosPay v5.0 Regulatory Audit Retention Period: 11.0 years."),
        ("HeliosPay v5.0 standard escalation SLA minutes", "HeliosPay v5.0 Standard Escalation SLA: 15 minutes."),
        ("HeliosPay v5.0 maximum single instant wire limit USD", "HeliosPay v5.0 Maximum Single Instant Wire Limit: 500,000 USD."),
        ("HeliosPay v5.0 corridor APAC-B7 base risk base fee bps", "HeliosPay v5.0 Corridor APAC-B7: Base Risk 20, Base Fee 46 bps."),
    ],
}

# Ultra-dense symbolic key-value cards (~55-80 tok, ~2.3-2.9x shorter than MICRO_RAG_CARDS!)
SYMBOLIC_CARDS: Dict[str, str] = {
    "A_heliospay": (
        "HP4.2|Cut:16:40SGT|Res:14.5%|Qrm:4-of-7|Ret:9.5y|LCO:Dr. Maren Lindholm|SLA:22m|Max:420,000USD|"
        "APAC-B7:12/38bps|EMEA-K3:18/52bps|LATAM-Q9:31/74bps|"
        "HP-5089:Corridor Liquidity Halt|HP-3314:Beneficiary Sanctions Mismatch|HP-2901:Dual-Key Signature Expiry"
    ),
    "B_nvx418": (
        "NVX-418|Gen:Celviranib|ID:VR-2026-418B|Spon:Virelia Therapeutics|PI:Prof. Kenji Takahashi|"
        "Lab:NordicBio-Oslo|t1/2:18.4h|Store:2.5-6.0C(45m)|Bio:sTREM-42|Stop:eGFR<38mL/min|Antidote:Thaloxene-7 3.2mg/kg IV"
    ),
    "C_lithox9": (
        "Litho-X9|FW:EUV-OS 7.3.4|WL:13.52nm|Tmax:415K|Vac:1.8e-6Pa|Eng:Elena Kowalski|"
        "PM:140,000wafers|Pmax:365W|WPH:185/115|LX-771:Tin Droplet Generator Jitter|LX-812:Collector Mirror Haze Alarm(>340W,>4.5%)"
    ),
    "D_gridops": (
        "GridPulse-9|FW:GP-SCADA 5.8.1|Disp:Tomasz Zielinski|Shed:49.50Hz|BlkStart:45m|Telem:250ms|"
        "SOC>=80%:-40MW|NORTH-Z2:180MW/42|DESERT-Z8:310MW/71|GP-440:Inverter Harmonic Drift(THD>3.8%)|GP-712:Tie-Line Thermal Overload(>1,450MVA)"
    ),
    "E_customs": (
        "Meridian-C3|EDI:MERIDIAN-EDI 3.9|Dir:Nadia Benali|Bond:2.4x|Hold:72h|Ret:7.5y|HiVal:>250,000USD|"
        "CRYO-M1:6%|OPTIC-K8:14%|MC-41:Certificate of Origin Discrepancy|MC-63:Late Manifest Filing(>6h)"
    ),
    "A_heliospay_v50": (
        "HP5.0|Cut:17:15SGT|Res:16.0%|Qrm:5-of-9|Ret:11.0y|LCO:Viktor Lindqvist|SLA:15m|Max:500,000USD|"
        "APAC-B7:20/46bps|EMEA-K3:24/60bps|LATAM-Q9:35/82bps"
    ),
}

# Thematic clusters (4 clusters per domain, 2-3 facts each) for Exploration 1 (Fact-CRSP Bank)
FACT_CLUSTERS: Dict[str, List[Tuple[str, List[int]]]] = {
    "A_heliospay": [
        ("HeliosPay v4.2 daily settlement cutoff SGT mandatory reserve buffer percentage SLA escalation review minutes", [0, 1, 5]),
        ("HeliosPay v4.2 Lead Compliance Officer Maren Lindholm Cold Vault Quorum hardware keys audit retention years max wire limit USD", [2, 3, 4, 6]),
        ("HeliosPay v4.2 error halt codes HP-5089 liquidity HP-3314 sanctions HP-2901 signature expiry", [7, 8, 9]),
        ("HeliosPay v4.2 corridor APAC-B7 LATAM-Q9 base risk score base fee bps", [10, 11]),
    ],
    "B_nvx418": [
        ("NVX-418 generic name Celviranib protocol ID VR-2026-418B sponsor organization Virelia", [0, 1, 2]),
        ("NVX-418 Principal Investigator Kenji Takahashi central biomarker laboratory NordicBio-Oslo", [3, 4]),
        ("NVX-418 plasma elimination half-life hours cold-chain storage temperature excursion minutes", [5, 6]),
        ("NVX-418 toxicity biomarker sTREM-42 renal stopping eGFR threshold rescue antidote Thaloxene-7 IV dose", [7, 8, 9]),
    ],
    "C_lithox9": [
        ("Litho-X9 control firmware EUV-OS operating wavelength nm pellicle maximum safe temperature Kelvin", [0, 1, 2]),
        ("Litho-X9 chamber vacuum floor pressure Pa Chief Fab Engineer Elena Kowalski", [3, 4]),
        ("Litho-X9 preventive maintenance wafers laser source power ceiling watts nominal capped wafer throughput wph", [5, 6, 7]),
        ("Litho-X9 diagnostic fault codes LX-771 droplet jitter LX-812 mirror haze alarm", [8, 9]),
    ],
    "D_gridops": [
        ("GridPulse-9 SCADA firmware Chief Grid Dispatcher Tomasz Zielinski emergency shedding frequency floor Hz", [0, 1, 2]),
        ("GridPulse-9 black-start recovery cap minutes substation telemetry interval milliseconds battery SOC stress relief", [3, 4, 9]),
        ("GridPulse-9 fault codes GP-440 harmonic drift THD GP-712 tie-line thermal overload MVA", [5, 6]),
        ("GridPulse-9 balancing zones NORTH-Z2 DESERT-Z8 base reserve MW base tariff USD/MWh", [7, 8]),
    ],
    "E_customs": [
        ("Meridian-C3 EDI portal version Port Authority Director Nadia Benali customs bond multiplier invoice", [0, 1, 2]),
        ("Meridian-C3 inspection hold window hours archive retention years high-value surcharge threshold USD", [3, 4, 5]),
        ("Meridian-C3 audit code MC-41 origin discrepancy penalty code MC-63 late manifest filing", [6, 7]),
        ("Meridian-C3 commodity classes CRYO-M1 OPTIC-K8 base duty percentage rate", [8, 9]),
    ],
    "A_heliospay_v50": [
        ("HeliosPay v5.0 daily settlement cutoff SGT mandatory reserve buffer percentage SLA escalation minutes", [0, 1, 5]),
        ("HeliosPay v5.0 Lead Compliance Officer Viktor Lindqvist Cold Vault Quorum keys audit retention years max wire limit USD", [2, 3, 4, 6]),
        ("HeliosPay v5.0 corridor APAC-B7 base risk score base fee bps", [7]),
    ],
}


# ---------------------------------------------------------------------------
# 2. Model-Agnostic Helpers (Works Identically on Qwen3-4B & Eurus-2-7B!)
# ---------------------------------------------------------------------------

def extract_generic_chat_template(tokenizer) -> Tuple[ChatTemplateTokens, List[int]]:
    s_tok, u_tok = "ZZSYSCONTENTZZ", "ZZUSERCONTENTZZ"
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": s_tok}, {"role": "user", "content": u_tok}],
        tokenize=False, add_generation_prompt=True,
    )
    p_sys, rest = rendered.split(s_tok, 1)
    p_mid, p_post = rest.split(u_tok, 1)
    sys_open = tokenizer.encode(p_sys, add_special_tokens=False)
    sys_close_user_open = tokenizer.encode(p_mid, add_special_tokens=False)
    user_close_asst_open = tokenizer.encode(p_post, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    for cand in ("<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(cand)
        if isinstance(tid, int) and tid >= 0 and tid in sys_close_user_open:
            eos_id = tid
            break
    tmpl = ChatTemplateTokens(sys_open, sys_close_user_open, user_close_asst_open, [int(eos_id)])
    # Detect if Qwen3 thinking tag exists in vocab
    think_tid = tokenizer.convert_tokens_to_ids("<think>")
    has_think = isinstance(think_tid, int) and think_tid >= 0 and think_tid != tokenizer.unk_token_id
    no_think_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False) if has_think else []
    return tmpl, no_think_ids


def build_prequery_ids_or_embeds(
    s_emb, tmpl: ChatTemplateTokens, no_think_ids: List[int],
    q_ids: List[int],
    r_ids: Optional[List[int]] = None,
    ctx_bundle: Optional[Dict[str, Any]] = None,
    prequery_text_ids: Optional[List[int]] = None,
    prequery_sp: Optional[torch.Tensor] = None,
    sys_override_ids: Optional[List[int]] = None,
    device=None, dtype=None,
) -> Tuple[Optional[List[int]], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Universal builder for PreQuery text OR layer-0 virtual-token/memory-embedding injection.
    Returns (ids_if_pure_text, embeds_if_sp, labels_if_r_ids).
    """
    user_open = tmpl.sys_close_user_open[len(tmpl.im_end):]
    asst_open = tmpl.user_close_asst_open[len(tmpl.im_end):]

    sys_ids = sys_override_ids if sys_override_ids is not None else (ctx_bundle["sys_text_ids"] if ctx_bundle else None)
    hist = ctx_bundle["history_turns_ids"] if ctx_bundle else None
    rag = ctx_bundle["rag_ids"] if ctx_bundle else None

    pre_ids: List[int] = list(tmpl.sys_open)
    if sys_ids:
        pre_ids.extend(sys_ids)
    pre_ids.extend(tmpl.im_end)
    if hist:
        for u_i, a_i in hist:
            pre_ids.extend(user_open)
            pre_ids.extend(u_i)
            pre_ids.extend(tmpl.im_end)
            pre_ids.extend(asst_open)
            pre_ids.extend(a_i)
            pre_ids.extend(tmpl.im_end)
    pre_ids.extend(user_open)
    if rag:
        pre_ids.extend(rag)
    if prequery_text_ids:
        pre_ids.extend(prequery_text_ids)

    post_ids: List[int] = list(q_ids) + list(tmpl.user_close_asst_open) + list(no_think_ids)

    if prequery_sp is None:
        prompt_ids = pre_ids + post_ids
        if r_ids is None:
            return prompt_ids, None, None
        full = prompt_ids + list(r_ids)
        lbl = torch.tensor([[-100] * len(prompt_ids) + list(r_ids)], dtype=torch.long, device=device)
        return full, None, lbl

    # Continuous input embeddings with prequery_sp inserted right before q_ids
    e_pre = s_emb(torch.tensor(pre_ids, dtype=torch.long, device=device)).to(dtype)
    e_sp = prequery_sp.to(device=device, dtype=dtype)
    if r_ids is None:
        e_post = s_emb(torch.tensor(post_ids, dtype=torch.long, device=device)).to(dtype)
        e_full = torch.cat([e_pre, e_sp, e_post], dim=0).unsqueeze(0)
        return None, e_full, None
    post_all = post_ids + list(r_ids)
    e_post = s_emb(torch.tensor(post_all, dtype=torch.long, device=device)).to(dtype)
    e_full = torch.cat([e_pre, e_sp, e_post], dim=0).unsqueeze(0)
    prompt_len = len(pre_ids) + e_sp.size(0) + len(post_ids)
    lbl = torch.tensor([[-100] * prompt_len + list(r_ids)], dtype=torch.long, device=device)
    return None, e_full, lbl


@torch.no_grad()
def batch_generate_universal(
    model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
    questions: List[str],
    ctx_bundle: Optional[Dict[str, Any]] = None,
    prequery_texts: Optional[List[str]] = None,
    prequery_sps: Optional[List[Optional[torch.Tensor]]] = None,
    sys_texts: Optional[List[str]] = None,
    batch_size: int = 16, max_new_tokens: int = 96,
) -> List[str]:
    """
    Model-agnostic left-padded greedy generator supporting either pure text OR per-query
    layer-0 virtual tokens / memory embeddings at PreQuery across 0 -> 4096 tokens.
    """
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_vec = s_emb(torch.tensor([pad_id], device=device)).to(dtype)
    eos_ids = list(set([tokenizer.eos_token_id] + list(tmpl.im_end)))
    model.eval()
    model.config.use_cache = True

    use_sp = prequery_sps is not None and any(sp is not None for sp in prequery_sps)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
    L_ctx = ctx_bundle["target_len"] if ctx_bundle else 0
    is_large = int(getattr(model.config, "hidden_size", 2560)) >= 3072
    if vram_gb < 18.0:
        if L_ctx >= 2048:
            batch_size = 1
        elif L_ctx >= 1024:
            batch_size = min(batch_size, 2)
        else:
            batch_size = min(batch_size, 6 if is_large else 8)
    elif vram_gb < 35.0 and L_ctx >= 2048:
        batch_size = 1 if is_large else min(batch_size, 2)
    elif L_ctx >= 4096:
        batch_size = min(batch_size, 4 if is_large else 8)

    outs: List[str] = []
    for st in range(0, len(questions), batch_size):
        bq = questions[st : st + batch_size]
        bpq = prequery_texts[st : st + batch_size] if prequery_texts else [""] * len(bq)
        bsp = prequery_sps[st : st + batch_size] if prequery_sps else [None] * len(bq)
        bsys = sys_texts[st : st + batch_size] if sys_texts else [None] * len(bq)

        if not use_sp:
            seqs = []
            for q, pq, stxt in zip(bq, bpq, bsys):
                qi = tokenizer.encode(q, add_special_tokens=False)
                pqi = tokenizer.encode(pq, add_special_tokens=False) if pq else None
                si = tokenizer.encode(stxt, add_special_tokens=False) if stxt else None
                pids, _, _ = build_prequery_ids_or_embeds(
                    s_emb, tmpl, no_think_ids, qi, None, ctx_bundle, pqi, None, si, device, dtype
                )
                seqs.append(pids)
            B = len(seqs)
            ml = max(len(x) for x in seqs)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, ml), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, ml - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
                am[i, ml - len(s):] = 1
            out_ids = model.generate(
                input_ids=inp, attention_mask=am, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids, use_cache=True,
            )
            for row in out_ids:
                outs.append(tokenizer.decode(row[ml:], skip_special_tokens=True))
            del inp, am, out_ids
        else:
            seq_e = []
            for q, pq, sp, stxt in zip(bq, bpq, bsp, bsys):
                qi = tokenizer.encode(q, add_special_tokens=False)
                pqi = tokenizer.encode(pq, add_special_tokens=False) if pq else None
                si = tokenizer.encode(stxt, add_special_tokens=False) if stxt else None
                if sp is None:
                    pids, _, _ = build_prequery_ids_or_embeds(
                        s_emb, tmpl, no_think_ids, qi, None, ctx_bundle, pqi, None, si, device, dtype
                    )
                    e = s_emb(torch.tensor(pids, dtype=torch.long, device=device)).to(dtype)
                else:
                    _, e_full, _ = build_prequery_ids_or_embeds(
                        s_emb, tmpl, no_think_ids, qi, None, ctx_bundle, pqi, sp, si, device, dtype
                    )
                    e = e_full.squeeze(0)
                seq_e.append(e)
            B = len(seq_e)
            ml = max(x.size(0) for x in seq_e)
            d = seq_e[0].size(1)
            padded = pad_vec.expand(B, ml, d).clone()
            am = torch.zeros((B, ml), dtype=torch.long, device=device)
            for i, x in enumerate(seq_e):
                L = x.size(0)
                padded[i, ml - L:, :] = x
                am[i, ml - L:] = 1
            out_ids = model.generate(
                inputs_embeds=padded, attention_mask=am, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids, use_cache=True,
            )
            for row in out_ids:
                outs.append(tokenizer.decode(row, skip_special_tokens=True))
            del padded, am, out_ids
        torch.cuda.empty_cache()
    return outs


# ---------------------------------------------------------------------------
# 3. Zero-Oracle Hybrid Retriever (Reuses Frozen Backbone Embeddings + Lexical)
# ---------------------------------------------------------------------------

class FrozenBackboneMicroRetriever:
    """
    100% model-agnostic retriever reusing ONLY the frozen backbone's own last-layer mean
    hidden state (cosine sim) + IDF-weighted lexical overlap. Zero external embedding models!
    """

    def __init__(self, model, tokenizer, entries: List[Tuple[str, Any]], sem_w: float = 0.50, lex_w: float = 0.50):
        self.model = model
        self.tokenizer = tokenizer
        self.sem_w = sem_w
        self.lex_w = lex_w
        self.items = [val for _, val in entries]
        self.texts = [txt for txt, _ in entries]
        self.toks = [self._tokenize_lex(t) for t in self.texts]
        # Compute simple IDF weights over entries
        N = max(1, len(self.toks))
        df: Dict[str, int] = {}
        for ts in self.toks:
            for w in ts:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((N + 1.0) / (c + 0.5)) + 0.5 for w, c in df.items()}
        self.embs = torch.stack([self._embed(t) for t in self.texts], dim=0)  # [N, d]

    @staticmethod
    def _tokenize_lex(text: str) -> set:
        stop = {
            "the", "what", "is", "are", "in", "for", "of", "to", "a", "an", "and", "or",
            "does", "do", "under", "on", "at", "by", "from", "which", "who", "how", "many",
            "state", "give", "specify", "name", "exact", "must", "be", "with", "when", "below", "above",
        }
        toks = set(re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower()))
        return {t for t in toks if len(t) >= 2 and t not in stop}

    @torch.no_grad()
    def _embed(self, text: str) -> torch.Tensor:
        device = next(self.model.parameters()).device
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        h = self.model.model(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
        return F.normalize(h, dim=-1).cpu()

    def retrieve(self, query: str, top_k: int = 1) -> List[Tuple[int, Any, float]]:
        q_emb = self._embed(query)
        q_lex = self._tokenize_lex(query)
        q_den = sum(self.idf.get(w, 1.0) for w in q_lex) + 1e-6
        sims = (self.embs @ q_emb).tolist()
        scored = []
        for idx, sem_s in enumerate(sims):
            ov = q_lex & self.toks[idx]
            lex_s = sum(self.idf.get(w, 1.0) for w in ov) / q_den
            score = self.sem_w * sem_s + self.lex_w * lex_s
            scored.append((idx, self.items[idx], float(score)))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# 4. Strict Zero-Leakage Self-Study Multi-Paraphrase Synthesizer
# ---------------------------------------------------------------------------

def synthesize_self_study_facts(
    model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
    dom: str, seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generate diverse synthetic training paraphrases STRICTLY from raw DOC_X_TEXT and q_train
    (NEVER touching held-out q_test!), plus cache Top-64 teacher logits from (frozen_model + DOC_X).
    """
    facts = ALL_FACTS_RAW[dom]
    doc_text = DOC_TEXTS_ALL[dom]
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    doc_ids = tokenizer.encode(
        "Use the following internal specification strictly to answer accurately and concisely:\n\n" + doc_text,
        add_special_tokens=False,
    )

    # 1) Ask frozen model to generate 5 natural paraphrases of each q_train (zero test-set contact!)
    para_prompts = [
        (
            f"Rewrite the following policy lookup question in 5 concise, distinct natural ways "
            f"(one per line, numbered 1-5, keeping all entity names accurate, no answers):\n"
            f"Question: {q_tr}"
        )
        for q_tr, _, _, _ in facts
    ]
    para_outs = batch_generate_universal(
        model, tokenizer, tmpl, no_think_ids, para_prompts,
        sys_texts=[doc_text] * len(para_prompts), batch_size=16, max_new_tokens=220,
    )

    all_syn: List[Dict[str, Any]] = []
    for f_idx, ((q_tr, _, gold_ans, kws), raw_p) in enumerate(zip(facts, para_outs)):
        # Parse generated paraphrases cleanly
        cands = [q_tr]
        for ln in raw_p.splitlines():
            ln_c = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", ln).strip().strip('"').strip("'")
            if 15 <= len(ln_c) <= 220 and "?" in ln_c and ln_c.lower() not in {c.lower() for c in cands}:
                cands.append(ln_c)
            if len(cands) >= 6:
                break
        # Add 3 deterministic stylistic paraphrases for robustness across phrasing templates
        templates = [
            f"Quick specification check: {q_tr}",
            f"Look up the exact constant for this request: {q_tr}",
            f"Please state concisely: {q_tr}",
        ]
        for tq in templates:
            if len(cands) < 7:
                cands.append(tq)

        # Concise direct gold answer target (starts immediately with exact literal constant!)
        concise_ans = f"{gold_ans}."
        r_ids = tokenizer.encode(concise_ans, add_special_tokens=False) + list(tmpl.im_end)

        # Cache Top-64 teacher distribution from (frozen_model + DOC_X) for each synthetic paraphrase
        for q_syn in cands:
            qi = tokenizer.encode(q_syn, add_special_tokens=False)
            full_ids, _, lbl = build_prequery_ids_or_embeds(
                s_emb, tmpl, no_think_ids, qi, r_ids, None, None, None, doc_ids, device, dtype
            )
            with torch.no_grad():
                e_t = s_emb(torch.tensor([full_ids], dtype=torch.long, device=device)).to(dtype)
                z = compute_response_logits_fast(model, e_t, lbl)[0]
                probs = F.softmax(z, dim=-1)
                tp, ti = torch.topk(probs, 64, dim=-1)
                tp = tp / tp.sum(dim=-1, keepdim=True)
            all_syn.append({
                "fact_idx": f_idx,
                "q_text": q_syn,
                "q_ids": qi,
                "r_text": concise_ans,
                "r_ids": r_ids,
                "gold_ans": gold_ans,
                "kws": kws,
                "ti": ti.cpu(),
                "tp": tp.to(torch.float16).cpu(),
            })
    return all_syn


def grade_fact_list(preds: List[str], facts_tuples: List[Tuple[str, str, str, List[str]]]) -> Dict[str, Any]:
    ok = 0
    for pred, (_, _, _, kws) in zip(preds, facts_tuples):
        p_low = pred.lower()
        # Require all keywords (handling alternative forms like ["4-of-7", "4 of 7"] or ["420,000", "420000"])
        if len(kws) == 2 and (
            kws[0].replace(",", "") == kws[1].replace(",", "")
            or kws[0].replace("-", " ") == kws[1].replace("-", " ")
            or kws[1] in kws[0]
        ):
            passed = any(k in p_low for k in kws)
        elif len(kws) == 3 and "1.8" in kws[0]:
            passed = any(k in p_low for k in kws)
        else:
            passed = all(k in p_low for k in kws)
        ok += int(passed)
    return {"acc": round(100.0 * ok / max(1, len(facts_tuples)), 2), "n_ok": ok, "n_total": len(facts_tuples)}


def stale_v42_rate(preds: List[str]) -> float:
    hits = sum(int(any(pat in p.lower() for pat in V42_STALE_PATTERNS)) for p in preds)
    return round(100.0 * hits / max(1, len(preds)), 2)


# ---------------------------------------------------------------------------
# 5. Exploration 1 Trainer: Model-Agnostic Layer-0 Fact-CRSP (@ PreQuery)
# ---------------------------------------------------------------------------

def train_fact_crsp_prompt(
    model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
    syn_items: List[Dict[str, Any]],
    init_text: str,
    prose_stream: List[int],
    null_pool: List[Dict[str, Any]],
    num_vectors: int = 8,
    num_updates: int = 55,
    batch_size: int = 8,
    lr_max: float = 0.015,
    max_rms: float = 0.22,
    lambda_inv: float = 0.20,
    lambda_null: float = 0.08,
    seed: int = 42,
    tag: str = "FactCRSP",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Train a compact layer-0 virtual-token soft prompt (e.g. L=8) placed at PreQuery with:
      - Self-Study Top-64 teacher distillation (RB-CE) + hard NLL anchor
      - Random preceding unrelated WikiText prefixes L_pre in {0, 128, 512, 1024}
      - Cross-context invariance KL (L_inv) aligning long-prefix PreQuery to clean L=0
      - Null-preservation KL (L_null) on generic non-domain queries
    100% RoPE-free & architecture-agnostic!
    """
    t0 = time.time()
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_vec = s_emb(torch.tensor([pad_id], device=device)).to(dtype).detach()

    sp = init_anchored_sp(s_emb, tokenizer, init_text, num_vectors=num_vectors, anchored=True)
    opt = torch.optim.AdamW([sp], lr=lr_max, betas=(0.9, 0.999), weight_decay=0.0)
    rng = random.Random(seed)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
    pre_lens = (0, 0, 128, 384, 768) if vram_gb < 18.0 else (0, 0, 128, 512, 1024)

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_max * 0.1 + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.config.use_cache = False
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt.zero_grad()

        tot_dist = 0.0
        for _ in range(batch_size):
            it = syn_items[rng.randrange(len(syn_items))]
            qi, ri = it["q_ids"], it["r_ids"]
            ti, tp = it["ti"].to(device), it["tp"].float().to(device)
            L_pre = rng.choice(pre_lens)
            if L_pre > 0:
                st = rng.randrange(max(1, len(prose_stream) - L_pre - 1))
                ctx_b = {"sys_text_ids": None, "history_turns_ids": None, "rag_ids": prose_stream[st : st + L_pre]}
                _, e0, l0 = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, ri, None, None, sp, None, device, dtype)
                _, ec, lc = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, ri, ctx_b, None, sp, None, device, dtype)
                be, bm, bl = pad_and_stack_train_batch([e0, ec], [l0, lc], pad_vec)
                z0, zc = compute_response_logits_fast(model, be, bl, attention_mask=bm)
                l_dist = 0.7 * hybrid_top64_distill_loss(zc, ti, tp) + 0.3 * F.cross_entropy(zc, torch.tensor(ri, device=device))
                l_inv = cross_context_invariance_kl(z0, zc, topk=32)
                loss = (l_dist + lambda_inv * l_inv) / batch_size
                del be, bm, bl, z0, zc
            else:
                _, ec, lc = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, ri, None, None, sp, None, device, dtype)
                zc = compute_response_logits_fast(model, ec, lc)[0]
                l_dist = 0.7 * hybrid_top64_distill_loss(zc, ti, tp) + 0.3 * F.cross_entropy(zc, torch.tensor(ri, device=device))
                loss = l_dist / batch_size
                del ec, lc, zc
            loss.backward()
            tot_dist += float(l_dist.item()) / batch_size

        # Null preservation on generic queries
        if lambda_null > 0.0 and null_pool:
            nit = null_pool[rng.randrange(len(null_pool))]
            _, en, ln = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, nit["q_ids"], nit["r_ids"], None, None, sp, None, device, dtype)
            zn = compute_response_logits_fast(model, en, ln)[0]
            l_null = hybrid_top64_distill_loss(zn, nit["ti"].to(device), nit["tp"].float().to(device))
            (lambda_null * l_null).backward()
            del en, ln, zn

        torch.nn.utils.clip_grad_norm_([sp], 1.0)
        opt.step()
        clamp_sp_rms_(sp, max_rms)
        if vram_gb < 18.0 and (step % 10 == 0):
            torch.cuda.empty_cache()

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    meta = {
        "tag": tag, "num_vectors": num_vectors, "params": int(sp.numel()),
        "final_rms": round(float(sp.detach().pow(2).mean().sqrt().item()), 4),
        "final_dist": round(tot_dist, 4),
        "train_sec": round(time.time() - t0, 1),
    }
    return sp.detach().clone(), meta


@torch.no_grad()
def build_generic_null_pool(model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int]) -> List[Dict[str, Any]]:
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    outs = batch_generate_universal(model, tokenizer, tmpl, no_think_ids, NULL_REPLAY_PROMPTS[:12], batch_size=12, max_new_tokens=40)
    pool = []
    for q, r in zip(NULL_REPLAY_PROMPTS[:12], outs):
        qi = tokenizer.encode(q, add_special_tokens=False)
        ri = tokenizer.encode(r.strip() or "Yes.", add_special_tokens=False)[:32] + list(tmpl.im_end)
        full_ids, _, lbl = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, ri, None, None, None, None, device, dtype)
        e = s_emb(torch.tensor([full_ids], dtype=torch.long, device=device)).to(dtype)
        z = compute_response_logits_fast(model, e, lbl)[0]
        tp, ti = torch.topk(F.softmax(z, dim=-1), 32, dim=-1)
        tp = tp / tp.sum(dim=-1, keepdim=True)
        pool.append({"q_ids": qi, "r_ids": ri, "ti": ti.cpu(), "tp": tp.to(torch.float16).cpu()})
    return pool


# ---------------------------------------------------------------------------
# 6. Exploration 2: Output-Side Non-Parametric Hidden-State kNN Memory
#    (100% Architecture-Agnostic, 0 Text Tokens, 0 Virtual Tokens!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_null_hidden_center(
    model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
) -> torch.Tensor:
    """
    Zero-leakage anisotropy removal (Ethayarajh 2019 / all-but-the-top mean centering):
    computes the mean final-layer hidden state strictly on generic NULL_REPLAY_PROMPTS
    (disjoint from both domain facts and OOD_24) to eliminate template-induced narrow-cone bias.
    """
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    hs = []
    for q in NULL_REPLAY_PROMPTS:
        qi = tokenizer.encode(q, add_special_tokens=False)
        pids, _, _ = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, None, None, None, None, None, device, dtype)
        inp = torch.tensor([pids], dtype=torch.long, device=device)
        h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1].float()
        hs.append(h.cpu())
        del inp
    return torch.stack(hs, dim=0).mean(dim=0)  # [d] float32 CPU


class HiddenStateKNNMemory:
    """
    Architecture-agnostic output-side kNN-LM factual datastore:
      - Offline: extracts null-centered L2-normalized final-layer hidden states h_{t-1} paired with y_t.
      - Supports BOTH naive With-Doc keys AND Manifold-Aligned Bare-Query keys (+ multi-length 0/512 prefix)!
      - Inference: KV-cached autoregressive decode with null-calibrated confidence-gated Top-k memory fusion.
    """

    def __init__(self, keys: torch.Tensor, vals: torch.Tensor, center: Optional[torch.Tensor] = None):
        # keys: [N, d] FP16 normalized on CUDA, vals: [N] int64 on CUDA, center: [d] float32 on CUDA
        self.keys = keys
        self.vals = vals
        self.center = center.to(keys.device).float() if center is not None else None

    def _norm(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        if self.center is not None:
            hf = hf - self.center
        return F.normalize(hf, dim=-1)

    @classmethod
    @torch.no_grad()
    def build_from_self_study(
        cls, model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
        syn_items: List[Dict[str, Any]],
        prose_stream: List[int],
        with_doc_text: Optional[str] = None,
        add_prefix_aug: bool = True,
        center: Optional[torch.Tensor] = None,
        seed: int = 42,
    ) -> Tuple["HiddenStateKNNMemory", Dict[str, Any]]:
        t0 = time.time()
        device = next(model.parameters()).device
        s_emb = model.get_input_embeddings()
        dtype = model.get_input_embeddings().weight.dtype
        doc_ids = tokenizer.encode(with_doc_text, add_special_tokens=False) if with_doc_text else None
        c_dev = center.to(device).float() if center is not None else None
        rng = random.Random(seed)

        key_list: List[torch.Tensor] = []
        val_list: List[int] = []

        aug_lens = [0, 512] if add_prefix_aug else [0]
        for it in syn_items:
            qi, ri = it["q_ids"], it["r_ids"]
            for L_pre in aug_lens:
                if L_pre > 0:
                    st = rng.randrange(max(1, len(prose_stream) - L_pre - 1))
                    ctx_b = {"sys_text_ids": None, "history_turns_ids": None, "rag_ids": prose_stream[st : st + L_pre]}
                else:
                    ctx_b = None
                full_ids, _, lbl = build_prequery_ids_or_embeds(
                    s_emb, tmpl, no_think_ids, qi, ri, ctx_b, None, None, doc_ids, device, dtype
                )
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0]  # [T, d]
                shift_h = h[:-1]
                shift_l = lbl[0, 1:]
                m = shift_l != -100
                hf = shift_h[m].float()
                if c_dev is not None:
                    hf = hf - c_dev
                hk = F.normalize(hf, dim=-1).to(torch.float16)
                yv = shift_l[m].tolist()
                key_list.append(hk.cpu())
                val_list.extend(yv)
                del inp, h

        keys = torch.cat(key_list, dim=0).to(device)
        vals = torch.tensor(val_list, dtype=torch.long, device=device)
        mem_kb = round((keys.numel() * 2 + vals.numel() * 8) / 1024.0, 1)
        return cls(keys, vals, center=center), {
            "num_entries": int(keys.size(0)),
            "mem_kb": mem_kb,
            "build_sec": round(time.time() - t0, 2),
        }

    @torch.no_grad()
    def max_sim_on_prompts(
        self, model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
        prompts: List[str], ctx_bundle: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        device = next(model.parameters()).device
        s_emb = model.get_input_embeddings()
        dtype = model.get_input_embeddings().weight.dtype
        kf = self.keys.float()
        ms = []
        for q in prompts:
            qi = tokenizer.encode(q, add_special_tokens=False)
            pids, _, _ = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, None, ctx_bundle, None, None, None, device, dtype)
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            h_last = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1]
            sim = float((kf @ self._norm(h_last)).max().item())
            ms.append(sim)
        return ms

    @torch.no_grad()
    def generate(
        self, model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
        questions: List[str],
        ctx_bundle: Optional[Dict[str, Any]] = None,
        tau: float = 0.72, alpha: float = 0.85, top_k: int = 8, temp: float = 0.04,
        max_new_tokens: int = 40,
    ) -> Tuple[List[str], Dict[str, Any]]:
        device = next(model.parameters()).device
        dtype = model.get_input_embeddings().weight.dtype
        s_emb = model.get_input_embeddings()
        lm_head = model.get_output_embeddings()
        eos_set = set([tokenizer.eos_token_id] + list(tmpl.im_end))
        kf = self.keys.float()  # [N, d]
        k_eff = min(top_k, int(kf.size(0)))

        outs = []
        triggered_steps = 0
        total_steps = 0
        step0_sims = []
        t0 = time.time()

        for q in questions:
            qi = tokenizer.encode(q, add_special_tokens=False)
            pids, _, _ = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, qi, None, ctx_bundle, None, None, None, device, dtype)
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            out = model.model(input_ids=inp, use_cache=True)
            pkv = out.past_key_values
            h_last = out.last_hidden_state[0, -1]  # [d]

            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                logits = lm_head(h_last.unsqueeze(0))[0].float()
                h_norm = self._norm(h_last)
                sims = kf @ h_norm  # [N]
                top_s, top_i = torch.topk(sims, k_eff)
                s_max = float(top_s[0].item())
                if step == 0:
                    step0_sims.append(s_max)
                total_steps += 1
                if s_max >= tau:
                    triggered_steps += 1
                    p_base = F.softmax(logits, dim=-1)
                    w = F.softmax(top_s / temp, dim=-1)
                    p_mem = torch.zeros_like(p_base)
                    p_mem.scatter_add_(0, self.vals[top_i], w)
                    p_mix = (1.0 - alpha) * p_base + alpha * p_mem
                    nxt = int(p_mix.argmax().item())
                else:
                    nxt = int(logits.argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                out = model.model(input_ids=nxt_t, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[0, -1]
            outs.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            del pkv, inp, out
        stats = {
            "tau": round(tau, 4),
            "trigger_rate_pct": round(100.0 * triggered_steps / max(1, total_steps), 1),
            "mean_step0_sim": round(sum(step0_sims) / max(1, len(step0_sims)), 4),
            "ms_per_query": round(1000.0 * (time.time() - t0) / max(1, len(questions)), 1),
        }
        return outs, stats


# ---------------------------------------------------------------------------
# 7. Exploration 3: Forward Text-to-Embedding Bottleneck Compressor (ICAE/xRAG)
#    (100% Architecture-Agnostic; Trained on Domains A-D, Zero-Shot on E & v5.0!)
# ---------------------------------------------------------------------------

class ForwardMemTokCompressor(nn.Module):
    """
    Lightweight architecture-agnostic bottleneck projector:
      Encode: [Emb(card_text); Q_enc (M vectors)] -> frozen backbone -> last M hidden states -> MLP -> M input embeddings.
      Decode: insert M compressed embeddings at PreQuery of frozen backbone.
    """

    def __init__(self, hidden_size: int, num_mem: int = 16, bottleneck: int = 256, init_emb: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_mem = num_mem
        if init_emb is not None:
            self.q_enc = nn.Parameter(init_emb.float().clone())
        else:
            self.q_enc = nn.Parameter(torch.randn(num_mem, hidden_size) * 0.02)
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, hidden_size)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.05))

    def compress(self, model, card_ids: List[int], target_rms: float = 0.12) -> torch.Tensor:
        device = next(model.parameters()).device
        dtype = model.get_input_embeddings().weight.dtype
        s_emb = model.get_input_embeddings()
        c_e = s_emb(torch.tensor(card_ids, dtype=torch.long, device=device)).to(dtype).detach()
        enc_in = torch.cat([c_e, self.q_enc.to(device=device, dtype=dtype)], dim=0).unsqueeze(0)
        h = model.model(inputs_embeds=enc_in, use_cache=False).last_hidden_state[0, -self.num_mem:, :].float()
        hn = self.norm(h)
        out = self.res_scale * hn + self.fc2(F.gelu(self.fc1(hn)))
        # Keep output on a bounded RMS sphere for safe PreQuery injection
        rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        out = out * (target_rms / rms).clamp_max(1.0)
        return out.to(dtype)


def train_memtok_compressor(
    model, tokenizer, tmpl: ChatTemplateTokens, no_think_ids: List[int],
    train_domains: List[str],
    syn_by_dom: Dict[str, List[Dict[str, Any]]],
    prose_stream: List[int],
    num_mem: int = 16, num_updates: int = 120, batch_size: int = 6, lr_max: float = 2e-3, seed: int = 42,
) -> Tuple[ForwardMemTokCompressor, Dict[str, Any]]:
    t0 = time.time()
    device = next(model.parameters()).device
    dtype = model.get_input_embeddings().weight.dtype
    s_emb = model.get_input_embeddings()
    d = int(model.config.hidden_size)
    init_e = init_anchored_sp(s_emb, tokenizer, "Compress and remember every exact policy constant, name, number, and error code.", num_mem, anchored=True).detach()
    comp = ForwardMemTokCompressor(d, num_mem=num_mem, bottleneck=256, init_emb=init_e).to(device)
    opt = torch.optim.AdamW(comp.parameters(), lr=lr_max, weight_decay=0.01)
    rng = random.Random(seed)

    card_ids_map = {dom: tokenizer.encode(MICRO_RAG_CARDS[dom], add_special_tokens=False) for dom in train_domains}
    recon_q_ids = tokenizer.encode("Repeat all key constants and error codes from the specification card verbatim.", add_special_tokens=False)
    pre_lens = (0, 0, 128, 512)

    for step in range(1, num_updates + 1):
        prog = (step - 1) / max(1, num_updates - 1)
        lr = lr_max * 0.1 + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.config.use_cache = False
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt.zero_grad()

        tot_l = 0.0
        for b_i in range(batch_size):
            dom = train_domains[rng.randrange(len(train_domains))]
            mem_v = comp.compress(model, card_ids_map[dom])
            if b_i == 0:
                # Autoencoding reconstruction auxiliary task on the card itself
                r_ids = card_ids_map[dom] + list(tmpl.im_end)
                _, ec, lc = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, recon_q_ids, r_ids, None, None, mem_v, None, device, dtype)
                z = compute_response_logits_fast(model, ec, lc)[0]
                loss = F.cross_entropy(z, torch.tensor(r_ids, device=device)) / batch_size
            else:
                it = syn_by_dom[dom][rng.randrange(len(syn_by_dom[dom]))]
                L_pre = rng.choice(pre_lens)
                ctx_b = None
                if L_pre > 0:
                    st = rng.randrange(max(1, len(prose_stream) - L_pre - 1))
                    ctx_b = {"sys_text_ids": None, "history_turns_ids": None, "rag_ids": prose_stream[st : st + L_pre]}
                _, ec, lc = build_prequery_ids_or_embeds(s_emb, tmpl, no_think_ids, it["q_ids"], it["r_ids"], ctx_b, None, mem_v, None, device, dtype)
                z = compute_response_logits_fast(model, ec, lc)[0]
                l_d = 0.7 * hybrid_top64_distill_loss(z, it["ti"].to(device), it["tp"].float().to(device)) + 0.3 * F.cross_entropy(z, torch.tensor(it["r_ids"], device=device))
                loss = l_d / batch_size
            loss.backward()
            tot_l += float(loss.item())
            del ec, lc, z, mem_v
        torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
        opt.step()
        if step in (1, 40, 80, num_updates):
            print(f"  [MemTok_Comp M={num_mem}] step {step:3d}/{num_updates} | loss={tot_l:.4f} | t={time.time()-t0:.1f}s", flush=True)

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    return comp, {
        "num_mem": num_mem,
        "params": sum(p.numel() for p in comp.parameters()),
        "train_domains": train_domains,
        "final_loss": round(tot_l, 4),
        "train_sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 8. Main Orchestrator (Parts A, B, C, D on Qwen3-4B + Part E on 7.62B Non-Tied)
# ---------------------------------------------------------------------------

def run_qwen4b_suite(results: Dict[str, Any]):
    opt_dtype = get_optimal_dtype()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
    print(f"\n=== Loading Qwen3-4B Backbone (M2RL-SFT) | dtype={opt_dtype} | vram={vram_gb:.1f}GB ===", flush=True)
    results["meta"]["dtype_4b"] = str(opt_dtype)
    tok = AutoTokenizer.from_pretrained(MODEL_4B)
    tmpl, no_think_ids = extract_generic_chat_template(tok)
    model = AutoModelForCausalLM.from_pretrained(MODEL_4B, dtype=opt_dtype, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # Token budget audit across full doc, full Micro-RAG card, symbolic card, and atomic entries
    tok_audit = {}
    for d in DOM5 + ["A_heliospay_v50"]:
        full_t = len(tok.encode(DOC_TEXTS_ALL[d], add_special_tokens=False))
        card_t = len(tok.encode(MICRO_RAG_CARDS[d], add_special_tokens=False)) if d in MICRO_RAG_CARDS else None
        sym_t = len(tok.encode(SYMBOLIC_CARDS[d], add_special_tokens=False))
        atom_lens = [len(tok.encode(txt, add_special_tokens=False)) for _, txt in ATOMIC_FACTS[d]]
        tok_audit[d] = {
            "full_doc": full_t, "full_card": card_t, "symbolic_card": sym_t,
            "atomic_entry_mean": round(sum(atom_lens) / len(atom_lens), 1),
            "symbolic_compression_vs_card": round(card_t / sym_t, 2) if card_t else None,
        }
    results["meta"]["token_audit_qwen3"] = tok_audit
    print("  [Token Audit]", json.dumps(tok_audit), flush=True)

    prose_stream = load_nonrepeating_prose_stream(tok, min_tokens=16000)
    ctx_bundles = build_long_context_bundles(tok, tmpl, [0, 1024, 2048, 4096])
    domain_router = ZeroOracleDomainRouter(model, tok, DOMAIN_DESCRIPTORS, ood_threshold=0.22)
    datasets5 = build_all_5_datasets(seed=42)
    null_pool = build_generic_null_pool(model, tok, tmpl, no_think_ids)

    # Pre-synthesize zero-leakage Self-Study multi-paraphrase traces for all 5 domains + v5.0 (cached on disk!)
    syn_cache_p = os.path.join(OUT_DIR, "syn_cache_4b.pt")
    if os.path.exists(syn_cache_p):
        print(f"\n--- Loading cached Self-Study traces from {syn_cache_p} ---", flush=True)
        syn_by_dom = torch.load(syn_cache_p, weights_only=False)
    else:
        print("\n--- Synthesizing Zero-Leakage Self-Study Fact Traces (A-E + v5.0) ---", flush=True)
        syn_by_dom = {}
        for d in DOM5 + ["A_heliospay_v50"]:
            syn_by_dom[d] = synthesize_self_study_facts(model, tok, tmpl, no_think_ids, d, seed=42)
            print(f"  [Self-Study {d:15s}] {len(syn_by_dom[d])} traces from {len(ALL_FACTS_RAW[d])} facts", flush=True)
        torch.save(syn_by_dom, syn_cache_p)
    ood_qs = [q for q, _ in OOD_24_QUESTIONS]
    q_v5 = [q_te for _, q_te, _, _ in FACTS_A_V50]

    # ==================================================================
    # PART A: Exploration 4 — Pure-Text Extreme Micro-RAG Compression
    # ==================================================================
    print("\n=== PART A (Exploration 4): Atomic Micro-Retrieval & Ultra-Dense Symbolic Cards ===", flush=True)
    partA: Dict[str, Any] = {"helios_0_to_4096": {}, "five_domains_and_ood": {}, "symbolic_cardaware_kvpd_5dom": {}}

    atomic_retrievers = {
        d: FrozenBackboneMicroRetriever(model, tok, ATOMIC_FACTS[d], sem_w=0.45, lex_w=0.55)
        for d in DOM5 + ["A_heliospay_v50"]
    }

    # A1: HeliosPay v4.2 across L in {0, 1024, 2048, 4096}
    hq_test = [q_te for _, q_te, _, _ in FACTS_A]
    ret_a = atomic_retrievers["A_heliospay"]
    top1_a_texts = ["[Fact] " + ret_a.retrieve(q, 1)[0][1] + "\n" for q in hq_test]
    top2_a_texts = ["[Facts] " + " ".join(x[1] for x in ret_a.retrieve(q, 2)) + "\n" for q in hq_test]
    sym_a_texts = ["[Spec] " + SYMBOLIC_CARDS["A_heliospay"] + "\n"] * len(hq_test)
    card_a_texts = ["[Constants] " + MICRO_RAG_CARDS["A_heliospay"] + "\n"] * len(hq_test)

    # Measure atomic top-1 & top-2 exact retrieval hit rate on HeliosPay
    top1_hit = sum(int(ret_a.retrieve(q, 1)[0][0] == i) for i, q in enumerate(hq_test))
    top2_hit = sum(int(i in [x[0] for x in ret_a.retrieve(q, 2)]) for i, q in enumerate(hq_test))
    partA["helios_atomic_recall"] = {"top1_pct": round(100.0 * top1_hit / len(hq_test), 1), "top2_pct": round(100.0 * top2_hit / len(hq_test), 1)}
    print("  [Helios Atomic Recall]", partA["helios_atomic_recall"], flush=True)

    for L in (0, 1024, 2048, 4096):
        b = ctx_bundles[L]
        row = {}
        for name, pq_l in [
            ("Base_Frozen", None),
            ("Atomic_Top1_PreQuery", top1_a_texts),
            ("Atomic_Top2_PreQuery", top2_a_texts),
            ("Symbolic_Card_PreQuery", sym_a_texts),
            ("Full_MicroRAG_Card_PreQuery", card_a_texts),
        ]:
            t_g = time.time()
            outs = batch_generate_universal(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, prequery_texts=pq_l, max_new_tokens=64)
            g = grade_fact_list(outs, FACTS_A)
            inj_t = round(sum(len(tok.encode(x, add_special_tokens=False)) for x in pq_l) / len(pq_l), 1) if pq_l else 0.0
            row[name] = {**g, "injected_text_tokens": inj_t, "ms_per_query": round(1000.0 * (time.time() - t_g) / len(hq_test), 1)}
        partA["helios_0_to_4096"][str(L)] = row
        print(f"  [Part A Helios L={L:4d}] " + " | ".join(f"{k}={v['acc']:.1f}%({v['injected_text_tokens']}t)" for k, v in row.items()), flush=True)

    # A2: 5-Domain Auto-Routed (52 held-out paraphrased facts + 24 OOD)
    for strat in ("Atomic_Top1", "Atomic_Top2", "Symbolic_Card", "Full_MicroRAG_Card"):
        per_dom = {}
        tot_inj, tot_q, top1_hits_all = 0, 0, 0
        t_s = time.time()
        for d in DOM5:
            qs = [q_te for _, q_te, _, _ in ALL_FACTS_RAW[d]]
            pqs = []
            for idx_q, q in enumerate(qs):
                rd, _ = domain_router.route(q)
                if rd is None:
                    pqs.append("")
                elif strat == "Atomic_Top1":
                    r1 = atomic_retrievers[rd].retrieve(q, 1)[0]
                    if rd == d and r1[0] == idx_q:
                        top1_hits_all += 1
                    pqs.append("[Fact] " + r1[1] + "\n")
                elif strat == "Atomic_Top2":
                    r2 = atomic_retrievers[rd].retrieve(q, 2)
                    pqs.append("[Facts] " + " ".join(x[1] for x in r2) + "\n")
                elif strat == "Symbolic_Card":
                    pqs.append("[Spec] " + SYMBOLIC_CARDS[rd] + "\n")
                else:
                    pqs.append("[Constants] " + MICRO_RAG_CARDS[rd] + "\n")
            outs = batch_generate_universal(model, tok, tmpl, no_think_ids, qs, prequery_texts=pqs, max_new_tokens=64)
            per_dom[d] = grade_fact_list(outs, ALL_FACTS_RAW[d])["acc"]
            tot_inj += sum(len(tok.encode(p, add_special_tokens=False)) for p in pqs)
            tot_q += len(qs)
        # OOD 24
        ood_qs = [q for q, _ in OOD_24_QUESTIONS]
        ood_pqs = []
        for q in ood_qs:
            rd, _ = domain_router.route(q)
            if rd is None:
                ood_pqs.append("")
            elif strat == "Atomic_Top1":
                ood_pqs.append("[Fact] " + atomic_retrievers[rd].retrieve(q, 1)[0][1] + "\n")
            elif strat == "Atomic_Top2":
                ood_pqs.append("[Facts] " + " ".join(x[1] for x in atomic_retrievers[rd].retrieve(q, 2)) + "\n")
            elif strat == "Symbolic_Card":
                ood_pqs.append("[Spec] " + SYMBOLIC_CARDS[rd] + "\n")
            else:
                ood_pqs.append("[Constants] " + MICRO_RAG_CARDS[rd] + "\n")
        ood_outs = batch_generate_universal(model, tok, tmpl, no_think_ids, ood_qs, prequery_texts=ood_pqs, max_new_tokens=64)
        ood_ok = sum(int(grade_ood_response(o, kws)) for o, (_, kws) in zip(ood_outs, OOD_24_QUESTIONS))
        partA["five_domains_and_ood"][strat] = {
            "domains": per_dom,
            "mean_facts": round(sum(per_dom.values()) / 5.0, 2),
            "ood": round(100.0 * ood_ok / len(OOD_24_QUESTIONS), 2),
            "mean_injected_tokens": round(tot_inj / max(1, tot_q), 1),
            "top1_retrieval_recall_52": round(100.0 * top1_hits_all / tot_q, 1) if strat == "Atomic_Top1" else None,
            "ms_per_query": round(1000.0 * (time.time() - t_s) / (tot_q + len(ood_qs)), 1),
        }
        print(f"  [Part A 5-Dom {strat:18s}] {partA['five_domains_and_ood'][strat]}", flush=True)

    results["partA_extreme_microrag"] = partA
    save_results(results)

    # ==================================================================
    # PART C (Run Early — 0 Training!): Output-Side Non-Parametric kNN-FactMem (0 Text, 0 VTok!)
    # ==================================================================
    print("\n=== PART C (Exploration 2): Output-Side Hidden-State kNN-FactMem (0 Text, 0 VTok) ===", flush=True)
    partC: Dict[str, Any] = {"helios_0_to_4096": {}, "five_domains_and_ood": {}, "v42_to_v50_instant": {}}

    null_center_4b = compute_null_hidden_center(model, tok, tmpl, no_think_ids)
    knn_naive_a, m_kn = HiddenStateKNNMemory.build_from_self_study(
        model, tok, tmpl, no_think_ids, syn_by_dom["A_heliospay"], prose_stream,
        with_doc_text=DOC_A_TEXT, add_prefix_aug=False, center=null_center_4b, seed=42,
    )
    knn_bare_a, m_kb = HiddenStateKNNMemory.build_from_self_study(
        model, tok, tmpl, no_think_ids, syn_by_dom["A_heliospay"], prose_stream,
        with_doc_text=None, add_prefix_aug=True, center=null_center_4b, seed=42,
    )
    null_sims_a = knn_bare_a.max_sim_on_prompts(model, tok, tmpl, no_think_ids, NULL_REPLAY_PROMPTS)
    null_sims_s = sorted(null_sims_a)
    tau_cal = min(0.98, max(0.35, null_sims_s[int(0.95 * (len(null_sims_s) - 1))] + 0.03))
    partC["datastore_meta"] = {
        "naive_with_doc": m_kn, "manifold_aligned_bare": m_kb,
        "calibrated_tau": round(tau_cal, 4),
        "null_p50_sim": round(null_sims_s[len(null_sims_s) // 2], 4),
        "null_max_sim": round(max(null_sims_a), 4),
    }
    print("  [Part C Datastore & Gate]", partC["datastore_meta"], flush=True)

    for L in (0, 1024, 2048, 4096):
        b = ctx_bundles[L]
        o_n, st_n = knn_naive_a.generate(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, tau=tau_cal, alpha=0.85)
        o_b, st_b = knn_bare_a.generate(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, tau=tau_cal, alpha=0.85)
        partC["helios_0_to_4096"][str(L)] = {
            "kNN_Naive_WithDocKeys": {**grade_fact_list(o_n, FACTS_A), **st_n},
            "kNN_ManifoldAligned_BareKeys": {**grade_fact_list(o_b, FACTS_A), **st_b},
        }
        print(
            f"  [Part C Helios L={L:4d}] Naive={partC['helios_0_to_4096'][str(L)]['kNN_Naive_WithDocKeys']['acc']:.1f}% | "
            f"Aligned={partC['helios_0_to_4096'][str(L)]['kNN_ManifoldAligned_BareKeys']['acc']:.1f}% "
            f"(sim0={st_b['mean_step0_sim']:.3f}, {st_b['ms_per_query']}ms/q)",
            flush=True,
        )

    knns_5dom: Dict[str, HiddenStateKNNMemory] = {"A_heliospay": knn_bare_a}
    for d in DOM5[1:]:
        knns_5dom[d], _ = HiddenStateKNNMemory.build_from_self_study(
            model, tok, tmpl, no_think_ids, syn_by_dom[d], prose_stream,
            with_doc_text=None, add_prefix_aug=True, center=null_center_4b, seed=42,
        )
    global_keys = torch.cat([knns_5dom[d].keys for d in DOM5], dim=0)
    global_vals = torch.cat([knns_5dom[d].vals for d in DOM5], dim=0)
    knn_global = HiddenStateKNNMemory(global_keys, global_vals, center=null_center_4b)
    null_sims_g = sorted(knn_global.max_sim_on_prompts(model, tok, tmpl, no_think_ids, NULL_REPLAY_PROMPTS))
    tau_global = min(0.98, max(0.35, null_sims_g[int(0.95 * (len(null_sims_g) - 1))] + 0.03))

    for mode_name in ("AutoRouted_Domain_kNN", "Global_5Domain_kNN_NoRouter"):
        per_dom_c = {}
        t_c = time.time()
        for d in DOM5:
            qs = [q_te for _, q_te, _, _ in ALL_FACTS_RAW[d]]
            if mode_name == "Global_5Domain_kNN_NoRouter":
                outs, _ = knn_global.generate(model, tok, tmpl, no_think_ids, qs, tau=tau_global, alpha=0.85)
            else:
                outs = []
                for q in qs:
                    rd, _ = domain_router.route(q)
                    if rd is None:
                        outs.append(batch_generate_universal(model, tok, tmpl, no_think_ids, [q], max_new_tokens=40)[0])
                    else:
                        o1, _ = knns_5dom[rd].generate(model, tok, tmpl, no_think_ids, [q], tau=tau_cal, alpha=0.85)
                        outs.append(o1[0])
            per_dom_c[d] = grade_fact_list(outs, ALL_FACTS_RAW[d])["acc"]
        if mode_name == "Global_5Domain_kNN_NoRouter":
            ood_outs_c, st_ood = knn_global.generate(model, tok, tmpl, no_think_ids, ood_qs, tau=tau_global, alpha=0.85, max_new_tokens=64)
        else:
            ood_outs_c = []
            for q in ood_qs:
                rd, _ = domain_router.route(q)
                if rd is None:
                    ood_outs_c.append(batch_generate_universal(model, tok, tmpl, no_think_ids, [q], max_new_tokens=64)[0])
                else:
                    o1, _ = knns_5dom[rd].generate(model, tok, tmpl, no_think_ids, [q], tau=tau_cal, alpha=0.85, max_new_tokens=64)
                    ood_outs_c.append(o1[0])
            st_ood = {"tau": round(tau_cal, 4)}
        ood_ok_c = sum(int(grade_ood_response(o, kws)) for o, (_, kws) in zip(ood_outs_c, OOD_24_QUESTIONS))
        partC["five_domains_and_ood"][mode_name] = {
            "domains": per_dom_c,
            "mean_facts": round(sum(per_dom_c.values()) / 5.0, 2),
            "ood": round(100.0 * ood_ok_c / len(OOD_24_QUESTIONS), 2),
            "text_tokens": 0, "virtual_tokens": 0,
            "datastore_entries": int(global_keys.size(0)),
            "tau": round(tau_global if "Global" in mode_name else tau_cal, 4),
            "ood_trigger_rate_pct": st_ood.get("trigger_rate_pct"),
            "ms_per_query": round(1000.0 * (time.time() - t_c) / (52 + len(ood_qs)), 1),
        }
        print(f"  [Part C 5-Dom {mode_name}]", partC["five_domains_and_ood"][mode_name], flush=True)

    knn_v5, m_kv5 = HiddenStateKNNMemory.build_from_self_study(
        model, tok, tmpl, no_think_ids, syn_by_dom["A_heliospay_v50"], prose_stream,
        with_doc_text=None, add_prefix_aug=True, center=null_center_4b, seed=150,
    )
    ov5_0, _ = knn_v5.generate(model, tok, tmpl, no_think_ids, q_v5, tau=tau_cal, alpha=0.85)
    ov5_4k, _ = knn_v5.generate(model, tok, tmpl, no_think_ids, q_v5, ctx_bundle=ctx_bundles[4096], tau=tau_cal, alpha=0.85)
    partC["v42_to_v50_instant"] = {
        "build_sec": m_kv5["build_sec"], "mem_kb": m_kv5["mem_kb"], "grad_steps": 0,
        "L0_v50_facts": grade_fact_list(ov5_0, FACTS_A_V50)["acc"],
        "L0_stale_v42_pct": stale_v42_rate(ov5_0),
        "L4096_v50_facts": grade_fact_list(ov5_4k, FACTS_A_V50)["acc"],
        "L4096_stale_v42_pct": stale_v42_rate(ov5_4k),
    }
    print("  [Part C v4.2->v5.0 Instant kNN Swap]", partC["v42_to_v50_instant"], flush=True)
    del knn_naive_a, knns_5dom, knn_global, knn_v5
    torch.cuda.empty_cache()
    results["partC_knn_factmem"] = partC
    save_results(results)

    # A3: Atomic-Top1-Aware KV-PD Simultaneous Loading across ALL 5 Domains (Rules + Facts, No Intent Split, ~24 tok Micro-RAG!)
    print("\n=== PART A3: Atomic-Top1-Aware KV-PD Simultaneous Loading (5 Domains, No Intent Split) ===", flush=True)
    kv_mb = 2 if vram_gb < 18.0 else 4
    kv_eval_bs = 8 if vram_gb < 18.0 else 24
    kv_steps = 35 if vram_gb < 18.0 else 65
    kv_atom: Dict[str, torch.Tensor] = {}
    for idx, d in enumerate(DOM5):
        ret_d = atomic_retrievers[d]
        kv_atom[d], _ = train_kv_prefix_doc_card_aware(
            model, tok, tmpl, datasets5[d]["train"], ALL_5_DOCS[d], None,
            num_kv_tokens=16, num_updates=kv_steps, batch_size=16, micro_batch=kv_mb, lr_max=0.03,
            card_prob=0.50, seed=42 + idx, tag=f"KV_AtomAware_{d[:1]}",
            card_fn=lambda q, r=ret_d: "[Fact] " + r.retrieve(q, 1)[0][1],
        )
    atom_dom_res = {}
    tot_tok_at, tot_n_at, tot_gsec = 0, 0, 0.0
    for d in DOM5:
        atom_dom_res[d] = {}
        for sp_name, items in [("rules", datasets5[d]["test_rules"]), ("facts", datasets5[d]["test_facts"])]:
            qs = [x["question"] for x in items]
            routes = [domain_router.route(q)[0] for q in qs]
            preds = [""] * len(qs)
            by_rd: Dict[Optional[str], List[int]] = {}
            for i, rd in enumerate(routes):
                by_rd.setdefault(rd, []).append(i)
            for rd, idxs in by_rd.items():
                sub_q = [qs[i] for i in idxs]
                t_g = time.time()
                if rd is None:
                    stxts = [""] * len(idxs)
                    outs = gen_unified(model, tok, tmpl, sub_q, "sp", [], stxts, kv_eval_bs, 384, False)
                    kv_t = 0
                else:
                    stxts = ["[Fact] " + atomic_retrievers[rd].retrieve(q_i, 1)[0][1] for q_i in sub_q]
                    outs = gen_unified(model, tok, tmpl, sub_q, "kv", [kv_atom[rd]], stxts, kv_eval_bs, 384, False)
                    kv_t = 16
                tot_gsec += (time.time() - t_g)
                for q_i, st_i in zip(sub_q, stxts):
                    tot_tok_at += len(tok.encode(q_i, add_special_tokens=False)) + len(tok.encode(st_i, add_special_tokens=False)) + kv_t
                    tot_n_at += 1
                for i, o in zip(idxs, outs):
                    preds[i] = o
            ok = sum(int(grade_extended_response(o, it)) for o, it in zip(preds, items))
            atom_dom_res[d][sp_name] = round(100.0 * ok / len(items), 2)
    ood_ok_at = 0
    for q, kws in OOD_24_QUESTIONS:
        rd, _ = domain_router.route(q)
        if rd is None:
            o = gen_unified(model, tok, tmpl, [q], "sp", [], [""], 1, 128, False)[0]
        else:
            st_i = "[Fact] " + atomic_retrievers[rd].retrieve(q, 1)[0][1]
            o = gen_unified(model, tok, tmpl, [q], "kv", [kv_atom[rd]], [st_i], 1, 128, False)[0]
        ood_ok_at += int(grade_ood_response(o, kws))
    partA["atomic_top1_aware_kvpd_5dom"] = {
        "domains": atom_dom_res,
        "mean_rules": round(sum(atom_dom_res[d]["rules"] for d in DOM5) / 5.0, 2),
        "mean_facts": round(sum(atom_dom_res[d]["facts"] for d in DOM5) / 5.0, 2),
        "ood": round(100.0 * ood_ok_at / len(OOD_24_QUESTIONS), 2),
        "mean_prompt_tokens": round(tot_tok_at / max(1, tot_n_at), 1),
        "ms_per_query": round(1000.0 * tot_gsec / max(1, tot_n_at), 1),
    }
    print("  [Part A3 Atomic-Top1-Aware KV-PD 5-Dom]", partA["atomic_top1_aware_kvpd_5dom"], flush=True)
    del kv_atom
    torch.cuda.empty_cache()
    results["partA_extreme_microrag"] = partA
    save_results(results)

    # ==================================================================
    # PART B: Exploration 1 — Entity-Clustered Fact-CRSP Bank (@ PreQuery, 0 Text!)
    # ==================================================================
    print("\n=== PART B (Exploration 1): Entity-Clustered Fact-CRSP Bank (@ PreQuery, 0 Text) ===", flush=True)
    partB: Dict[str, Any] = {"helios_ablation_0_to_4096": {}, "five_domains_and_ood": {}, "v42_to_v50_swap": {}, "training_meta": {}}

    # B1: Monolithic L=32 vs Clustered L in {4, 8, 16} on HeliosPay v4.2 across 0 -> 4096
    c_steps = 25 if vram_gb < 18.0 else 55
    c_bs = 4 if vram_gb < 18.0 else 6
    c_lr = 0.028 if vram_gb < 18.0 else 0.016
    sp_mono_a, m_mono = train_fact_crsp_prompt(
        model, tok, tmpl, no_think_ids, syn_by_dom["A_heliospay"],
        MICRO_RAG_CARDS["A_heliospay"], prose_stream, null_pool,
        num_vectors=32, num_updates=45 if vram_gb < 18.0 else 80, batch_size=6 if vram_gb < 18.0 else 8,
        lr_max=0.022 if vram_gb < 18.0 else 0.015, max_rms=0.22,
        lambda_inv=0.20, lambda_null=0.08, seed=42, tag="Mono_FactCRSP_A_L32",
    )
    partB["training_meta"]["Mono_A_L32"] = m_mono

    cluster_router_a = FrozenBackboneMicroRetriever(
        model, tok, [(desc, ci) for ci, (desc, _) in enumerate(FACT_CLUSTERS["A_heliospay"])], sem_w=0.45, lex_w=0.55
    )
    # Check cluster routing accuracy on HeliosPay held-out test queries
    f_to_c_a = {fi: ci for ci, (_, fis) in enumerate(FACT_CLUSTERS["A_heliospay"]) for fi in fis}
    c_route_a = [cluster_router_a.retrieve(q, 1)[0][1] for q in hq_test]
    c_route_acc_a = round(100.0 * sum(int(c_route_a[i] == f_to_c_a[i]) for i in range(len(hq_test))) / len(hq_test), 1)
    partB["helios_cluster_routing_acc"] = c_route_acc_a
    print(f"  [Helios Cluster Routing Acc] {c_route_acc_a}%", flush=True)

    bank_a_by_L: Dict[int, List[torch.Tensor]] = {}
    for L_c in (4, 8, 16):
        c_sps = []
        t_bank = 0.0
        for ci, (cdesc, fis) in enumerate(FACT_CLUSTERS["A_heliospay"]):
            sub_syn = [it for it in syn_by_dom["A_heliospay"] if it["fact_idx"] in fis]
            init_txt = " ".join(ATOMIC_FACTS["A_heliospay"][fi][1] for fi in fis)
            sp_c, mc = train_fact_crsp_prompt(
                model, tok, tmpl, no_think_ids, sub_syn, init_txt, prose_stream, null_pool,
                num_vectors=L_c, num_updates=c_steps, batch_size=c_bs, lr_max=c_lr, max_rms=0.22,
                lambda_inv=0.20, lambda_null=0.08, seed=42 + ci, tag=f"FactBank_A_C{ci}_L{L_c}",
            )
            c_sps.append(sp_c)
            t_bank += mc["train_sec"]
        bank_a_by_L[L_c] = c_sps
        partB["training_meta"][f"Bank_A_4xL{L_c}"] = {"clusters": 4, "L_per_cluster": L_c, "total_train_sec": round(t_bank, 1)}

    for L in (0, 1024, 2048, 4096):
        b = ctx_bundles[L]
        row = {}
        # Monolithic L=32
        outs_m = batch_generate_universal(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, prequery_sps=[sp_mono_a] * len(hq_test), max_new_tokens=48)
        row["Monolithic_L32_PreQuery"] = {**grade_fact_list(outs_m, FACTS_A), "virtual_tokens": 32, "text_tokens": 0}
        for L_c in (4, 8, 16):
            sps_routed = [bank_a_by_L[L_c][ci] for ci in c_route_a]
            outs_c = batch_generate_universal(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, prequery_sps=sps_routed, max_new_tokens=48)
            row[f"Clustered_Bank_L{L_c}_PreQuery"] = {**grade_fact_list(outs_c, FACTS_A), "virtual_tokens": L_c, "text_tokens": 0}
        partB["helios_ablation_0_to_4096"][str(L)] = row
        print(f"  [Part B Helios L={L:4d}] " + " | ".join(f"{k}={v['acc']:.1f}%" for k, v in row.items()), flush=True)

    # B2: Full 5-Domain Auto-Routed Fact-CRSP Bank (L_cluster=8, 0 text tokens, 8 virtual tokens!)
    banks_5dom: Dict[str, List[torch.Tensor]] = {"A_heliospay": bank_a_by_L[8]}
    c_routers_5dom: Dict[str, FrozenBackboneMicroRetriever] = {"A_heliospay": cluster_router_a}
    for d in DOM5[1:]:
        c_routers_5dom[d] = FrozenBackboneMicroRetriever(
            model, tok, [(desc, ci) for ci, (desc, _) in enumerate(FACT_CLUSTERS[d])], sem_w=0.45, lex_w=0.55
        )
        c_sps = []
        for ci, (cdesc, fis) in enumerate(FACT_CLUSTERS[d]):
            sub_syn = [it for it in syn_by_dom[d] if it["fact_idx"] in fis]
            init_txt = " ".join(ATOMIC_FACTS[d][fi][1] for fi in fis)
            sp_c, _ = train_fact_crsp_prompt(
                model, tok, tmpl, no_think_ids, sub_syn, init_txt, prose_stream, null_pool,
                num_vectors=8, num_updates=c_steps, batch_size=c_bs, lr_max=c_lr, max_rms=0.22,
                lambda_inv=0.20, lambda_null=0.08, seed=42 + ci, tag=f"FactBank_{d[:1]}_C{ci}_L8",
            )
            c_sps.append(sp_c)
        banks_5dom[d] = c_sps

    t_b5 = time.time()
    per_dom_b = {}
    for d in DOM5:
        qs = [q_te for _, q_te, _, _ in ALL_FACTS_RAW[d]]
        sps = []
        for q in qs:
            rd, _ = domain_router.route(q)
            if rd is None:
                sps.append(None)
            else:
                ci = c_routers_5dom[rd].retrieve(q, 1)[0][1]
                sps.append(banks_5dom[rd][ci])
        outs = batch_generate_universal(model, tok, tmpl, no_think_ids, qs, prequery_sps=sps, max_new_tokens=48)
        per_dom_b[d] = grade_fact_list(outs, ALL_FACTS_RAW[d])["acc"]
    ood_qs = [q for q, _ in OOD_24_QUESTIONS]
    ood_sps = []
    for q in ood_qs:
        rd, _ = domain_router.route(q)
        ood_sps.append(banks_5dom[rd][c_routers_5dom[rd].retrieve(q, 1)[0][1]] if rd is not None else None)
    ood_outs_b = batch_generate_universal(model, tok, tmpl, no_think_ids, ood_qs, prequery_sps=ood_sps, max_new_tokens=64)
    ood_ok_b = sum(int(grade_ood_response(o, kws)) for o, (_, kws) in zip(ood_outs_b, OOD_24_QUESTIONS))
    partB["five_domains_and_ood"] = {
        "domains": per_dom_b,
        "mean_facts": round(sum(per_dom_b.values()) / 5.0, 2),
        "ood": round(100.0 * ood_ok_b / len(OOD_24_QUESTIONS), 2),
        "virtual_tokens_per_query": 8, "text_tokens": 0,
        "ms_per_query": round(1000.0 * (time.time() - t_b5) / (52 + len(ood_qs)), 1),
    }
    print("  [Part B 5-Dom Fact-CRSP Bank L=8]", partB["five_domains_and_ood"], flush=True)

    # B3: Instant Cluster-Swap Version Upgrade (v4.2 -> v5.0)
    t_v5 = time.time()
    c_router_v5 = FrozenBackboneMicroRetriever(
        model, tok, [(desc, ci) for ci, (desc, _) in enumerate(FACT_CLUSTERS["A_heliospay_v50"])], sem_w=0.45, lex_w=0.55
    )
    bank_v5 = []
    for ci, (cdesc, fis) in enumerate(FACT_CLUSTERS["A_heliospay_v50"]):
        sub_syn = [it for it in syn_by_dom["A_heliospay_v50"] if it["fact_idx"] in fis]
        init_txt = " ".join(ATOMIC_FACTS["A_heliospay_v50"][fi][1] for fi in fis)
        sp_c, _ = train_fact_crsp_prompt(
            model, tok, tmpl, no_think_ids, sub_syn, init_txt, prose_stream, null_pool,
            num_vectors=8, num_updates=c_steps, batch_size=c_bs, lr_max=c_lr, max_rms=0.22,
            lambda_inv=0.20, lambda_null=0.08, seed=150 + ci, tag=f"FactBank_v50_C{ci}_L8",
        )
        bank_v5.append(sp_c)
    v5_train_sec = round(time.time() - t_v5, 1)
    q_v5 = [q_te for _, q_te, _, _ in FACTS_A_V50]
    sps_v5 = [bank_v5[c_router_v5.retrieve(q, 1)[0][1]] for q in q_v5]
    outs_v5_0 = batch_generate_universal(model, tok, tmpl, no_think_ids, q_v5, prequery_sps=sps_v5, max_new_tokens=48)
    outs_v5_4k = batch_generate_universal(model, tok, tmpl, no_think_ids, q_v5, ctx_bundle=ctx_bundles[4096], prequery_sps=sps_v5, max_new_tokens=48)
    partB["v42_to_v50_swap"] = {
        "train_sec": v5_train_sec,
        "L0_v50_facts": grade_fact_list(outs_v5_0, FACTS_A_V50)["acc"],
        "L0_stale_v42_pct": stale_v42_rate(outs_v5_0),
        "L4096_v50_facts": grade_fact_list(outs_v5_4k, FACTS_A_V50)["acc"],
        "L4096_stale_v42_pct": stale_v42_rate(outs_v5_4k),
    }
    print("  [Part B v4.2->v5.0 Cluster Swap]", partB["v42_to_v50_swap"], flush=True)
    del sp_mono_a, bank_a_by_L, banks_5dom, bank_v5
    torch.cuda.empty_cache()
    results["partB_fact_crsp_bank"] = partB
    save_results(results)

    # ==================================================================
    # PART D: Exploration 3 — Forward Text-to-Embedding Compressor (Zero-Shot on E & v5.0!)
    # ==================================================================
    print("\n=== PART D (Exploration 3): Forward MemTok-Compressor (M=16 @ PreQuery, Zero-Shot E & v5.0) ===", flush=True)
    comp, comp_meta = train_memtok_compressor(
        model, tok, tmpl, no_think_ids, ["A_heliospay", "B_nvx418", "C_lithox9", "D_gridops"],
        syn_by_dom, prose_stream, num_mem=16,
        num_updates=60 if vram_gb < 18.0 else 120,
        batch_size=4 if vram_gb < 18.0 else 6,
        lr_max=2e-3, seed=42,
    )
    partD: Dict[str, Any] = {"training_meta": comp_meta, "seen_domains_A_to_D": {}, "zeroshot_unseen_E": {}, "zeroshot_unseen_v50": {}}
    with torch.no_grad():
        for L in (0, 4096):
            b = ctx_bundles[L]
            seen_accs = {}
            for d in ["A_heliospay", "B_nvx418", "C_lithox9", "D_gridops"]:
                c_ids = tok.encode(MICRO_RAG_CARDS[d], add_special_tokens=False)
                mv = comp.compress(model, c_ids)
                qs = [q_te for _, q_te, _, _ in ALL_FACTS_RAW[d]]
                outs = batch_generate_universal(model, tok, tmpl, no_think_ids, qs, ctx_bundle=b, prequery_sps=[mv] * len(qs), max_new_tokens=48)
                seen_accs[d] = grade_fact_list(outs, ALL_FACTS_RAW[d])["acc"]
            partD["seen_domains_A_to_D"][str(L)] = {**seen_accs, "mean": round(sum(seen_accs.values()) / 4.0, 2)}

            # TRUE ZERO-SHOT unseen Domain E (Meridian-C3)
            c_e = tok.encode(MICRO_RAG_CARDS["E_customs"], add_special_tokens=False)
            mv_e = comp.compress(model, c_e)
            qs_e = [q_te for _, q_te, _, _ in FACTS_E]
            outs_e = batch_generate_universal(model, tok, tmpl, no_think_ids, qs_e, ctx_bundle=b, prequery_sps=[mv_e] * len(qs_e), max_new_tokens=48)
            partD["zeroshot_unseen_E"][str(L)] = grade_fact_list(outs_e, FACTS_E)

            # TRUE ZERO-SHOT unseen HeliosPay v5.0
            c_v5 = tok.encode(SYMBOLIC_CARDS["A_heliospay_v50"], add_special_tokens=False)
            mv_v5 = comp.compress(model, c_v5)
            outs_v5 = batch_generate_universal(model, tok, tmpl, no_think_ids, q_v5, ctx_bundle=b, prequery_sps=[mv_v5] * len(q_v5), max_new_tokens=48)
            partD["zeroshot_unseen_v50"][str(L)] = {**grade_fact_list(outs_v5, FACTS_A_V50), "stale_v42_pct": stale_v42_rate(outs_v5)}

    print("  [Part D MemTok-Compressor]", json.dumps(partD), flush=True)
    del comp, model
    gc.collect()
    torch.cuda.empty_cache()
    results["partD_memtok_compressor"] = partD
    save_results(results)


def run_eurus7b_cross_arch(results: Dict[str, Any]):
    opt_dtype = get_optimal_dtype()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 40.0
    use_model_id = MODEL_7B
    quant_mode = "none"
    print(f"\n=== PART E: Cross-Architecture Verification | vram={vram_gb:.1f}GB | dtype={opt_dtype} ===", flush=True)
    if vram_gb >= 20.0:
        tok = AutoTokenizer.from_pretrained(MODEL_7B)
        model = AutoModelForCausalLM.from_pretrained(MODEL_7B, dtype=opt_dtype, device_map="cuda", attn_implementation="sdpa")
    else:
        # On 15-16GB T4, try 4-bit NF4 Eurus-2-7B-SFT first (~6GB VRAM), else fall back to native FP16 Qwen2.5-3B-Instruct
        loaded_7b_4bit = False
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=opt_dtype, bnb_4bit_use_double_quant=True,
            )
            tok = AutoTokenizer.from_pretrained(MODEL_7B)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_7B, quantization_config=bnb_cfg, device_map="cuda", attn_implementation="sdpa"
            )
            quant_mode = "nf4_4bit"
            loaded_7b_4bit = True
        except Exception as exc:
            print(f"  [Part E] 4-bit Eurus-7B unavailable ({exc}); falling back to native FP16 {MODEL_FALLBACK_3B}", flush=True)
        if not loaded_7b_4bit:
            use_model_id = MODEL_FALLBACK_3B
            tok = AutoTokenizer.from_pretrained(MODEL_FALLBACK_3B)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_FALLBACK_3B, dtype=opt_dtype, device_map="cuda", attn_implementation="sdpa"
            )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tmpl, no_think_ids = extract_generic_chat_template(tok)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    cfg = model.config
    partE: Dict[str, Any] = {
        "model_id": use_model_id,
        "quant_mode": quant_mode,
        "dtype": str(opt_dtype),
        "arch": {
            "model_type": getattr(cfg, "model_type", "unknown"),
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
            "params_B": round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
        },
        "helios_L0_and_L4096": {},
    }
    print("  [Part E Cross-Arch]", partE["arch"], "quant=", quant_mode, flush=True)

    prose_stream = load_nonrepeating_prose_stream(tok, min_tokens=16000)
    ctx_bundles = build_long_context_bundles(tok, tmpl, [0, 4096])
    null_pool = build_generic_null_pool(model, tok, tmpl, no_think_ids)
    syn_a = synthesize_self_study_facts(model, tok, tmpl, no_think_ids, "A_heliospay", seed=42)
    hq_test = [q_te for _, q_te, _, _ in FACTS_A]

    # 1) Atomic Top-1 / Top-2 & Symbolic Card
    ret_a = FrozenBackboneMicroRetriever(model, tok, ATOMIC_FACTS["A_heliospay"], sem_w=0.45, lex_w=0.55)
    top1_t = ["[Fact] " + ret_a.retrieve(q, 1)[0][1] + "\n" for q in hq_test]
    top2_t = ["[Facts] " + " ".join(x[1] for x in ret_a.retrieve(q, 2)) + "\n" for q in hq_test]
    sym_t = ["[Spec] " + SYMBOLIC_CARDS["A_heliospay"] + "\n"] * len(hq_test)
    card_t = ["[Constants] " + MICRO_RAG_CARDS["A_heliospay"] + "\n"] * len(hq_test)

    # 2) Entity-Clustered Fact-CRSP Bank (4 x L=8 @ PreQuery, 0 text!)
    c_router = FrozenBackboneMicroRetriever(
        model, tok, [(desc, ci) for ci, (desc, _) in enumerate(FACT_CLUSTERS["A_heliospay"])], sem_w=0.45, lex_w=0.55
    )
    c_route = [c_router.retrieve(q, 1)[0][1] for q in hq_test]
    bank_7b = []
    for ci, (cdesc, fis) in enumerate(FACT_CLUSTERS["A_heliospay"]):
        sub_syn = [it for it in syn_a if it["fact_idx"] in fis]
        init_txt = " ".join(ATOMIC_FACTS["A_heliospay"][fi][1] for fi in fis)
        sp_c, _ = train_fact_crsp_prompt(
            model, tok, tmpl, no_think_ids, sub_syn, init_txt, prose_stream, null_pool,
            num_vectors=8, num_updates=25 if vram_gb < 18.0 else 55,
            batch_size=4 if vram_gb < 18.0 else 6, lr_max=0.028 if vram_gb < 18.0 else 0.015,
            max_rms=0.22, lambda_inv=0.20, lambda_null=0.08, seed=42 + ci, tag=f"7B_FactBank_C{ci}_L8",
        )
        bank_7b.append(sp_c)
    sps_7b = [bank_7b[ci] for ci in c_route]

    # 3) Output-Side Null-Centered Manifold-Aligned kNN-FactMem (0 text, 0 virtual tok!)
    null_center_7b = compute_null_hidden_center(model, tok, tmpl, no_think_ids)
    knn_7b, m_k7 = HiddenStateKNNMemory.build_from_self_study(
        model, tok, tmpl, no_think_ids, syn_a, prose_stream,
        with_doc_text=None, add_prefix_aug=True, center=null_center_7b, seed=42,
    )
    null_s7 = sorted(knn_7b.max_sim_on_prompts(model, tok, tmpl, no_think_ids, NULL_REPLAY_PROMPTS))
    tau_7b = min(0.98, max(0.35, null_s7[int(0.95 * (len(null_s7) - 1))] + 0.03))
    partE["knn_meta"] = {**m_k7, "tau": round(tau_7b, 4), "null_max_sim": round(max(null_s7), 4)}

    for L in (0, 4096):
        b = ctx_bundles[L]
        row = {}
        for name, pq_l, sp_l in [
            ("Base_Frozen", None, None),
            ("Atomic_Top1_PreQuery", top1_t, None),
            ("Atomic_Top2_PreQuery", top2_t, None),
            ("Symbolic_Card_PreQuery", sym_t, None),
            ("Full_MicroRAG_Card_PreQuery", card_t, None),
            ("Clustered_FactCRSP_L8_PreQuery", None, sps_7b),
        ]:
            outs = batch_generate_universal(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, prequery_texts=pq_l, prequery_sps=sp_l, max_new_tokens=64)
            inj_t = round(sum(len(tok.encode(x, add_special_tokens=False)) for x in pq_l) / len(pq_l), 1) if pq_l else 0.0
            row[name] = {**grade_fact_list(outs, FACTS_A), "text_tokens": inj_t, "virtual_tokens": 8 if sp_l else 0}
        o_knn, st_knn = knn_7b.generate(model, tok, tmpl, no_think_ids, hq_test, ctx_bundle=b, tau=tau_7b, alpha=0.85)
        row["kNN_FactMem_Aligned"] = {**grade_fact_list(o_knn, FACTS_A), "text_tokens": 0, "virtual_tokens": 0, **st_knn}
        partE["helios_L0_and_L4096"][str(L)] = row
        print(f"  [Part E 7.62B Helios L={L:4d}] " + " | ".join(f"{k}={v['acc']:.1f}%" for k, v in row.items()), flush=True)

    results["partE_cross_arch_7b"] = partE
    save_results(results)
    del model, bank_7b, knn_7b
    gc.collect()
    torch.cuda.empty_cache()


def main():
    t0 = time.time()
    print("=" * 94, flush=True)
    print("Suite 14 (exp16): Model-Agnostic Factual Knowledge Compression & Extreme Micro-RAG Reduction", flush=True)
    print("=" * 94, flush=True)
    results: Dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        },
    }
    save_results(results)
    run_qwen4b_suite(results)
    run_eurus7b_cross_arch(results)
    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    save_results(results)
    print(f"\n=== Suite 14 (exp16) COMPLETE in {results['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
