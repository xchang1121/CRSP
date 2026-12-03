# Modular Injection for Frozen LLMs: Three Target Scenarios and Component Ablations

Unified reference implementation, experimental suites, verified JSON artifacts, 18 publication figures, CPU unit tests, and full technical manuscript organizing modular injection for strictly frozen large language models around **three target scenarios**.

## Three-Scenario Architecture

At runtime ([`src/universal_crsp.py`](src/universal_crsp.py)), the preceding context (`[System | Multi-Turn History | Long Archive]`) remains untouched at sequence start to preserve cross-tenant Automatic Prefix Caching (APC), while injected modules match the capacity boundary of each scenario:

| Target Scenario | Information Profile | Primary Solution | Offline Construction / Fallback |
| :--- | :--- | :--- | :--- |
| **1. Procedural Skills** (RL reasoning, coding, agents, formatting) | Low-entropy behavioral modulation over existing base knowledge | **Sliding `CRSP`** (low-RMS layer-0 virtual tokens, split-slot `pre_query` / `post_query`) | **Alg. 1 (`KV-Inv-CRSP`)** output-only KV inversion; **Alg. 2 (`Two-Stage TF-CRSP`)** teacher-free aligned-ref GRPO; byte-exact `safetensors` export + $`-10^9`$ mask |
| **2. Unseen Private Rules** (multi-condition enterprise logic) | Medium/high-entropy unseen decision rules requiring multi-layer routing | **Auto-Routed `KV-PD`** (all-layer KV prefix, single-domain isolation) | `Micro-RAG`-aware co-loading without intent splitting + **4-token Delta patch** (`v4.2 -> v5.0`) + prefix-randomized long-context option |
| **3. Unseen Literal Facts** (exact cutoffs, versions, error codes) | High-entropy arbitrary strings that degrade under continuous compression | **Pre-Query `Micro-RAG` (Alg. 3)** (zero-external-embedder frozen-backbone hybrid index, ~24 tok) | Zero-input-token option **`QD-kNN`** (null-centered context-free query forward pass + first-step similarity gate, 0.0 pp decay across `0 -> 4096`) |

## Quick Usage (`src/universal_crsp.py`)

```python
from universal_crsp import (
    AtomicPreQueryMemory,
    QueryDecoupledKNNFactMem,
    UnifiedCRSPEngine,
    UniversalChatTemplate,
    compute_null_hidden_center,
)

# 1. Pre-Query Micro-RAG (Alg. 3, zero external embedder, zero training)
embed_fn = AtomicPreQueryMemory.make_backbone_embed_fn(model, tokenizer)
micro_rag = AtomicPreQueryMemory(embed_fn, domain_descriptors, atomic_facts_by_domain)

# 2. Optional 0-input-token fallback: QD-kNN (0 text, 0 virtual tokens, 0 gradients)
tmpl = UniversalChatTemplate.from_tokenizer(tokenizer)
center = compute_null_hidden_center(model, tokenizer, tmpl, null_prompts)
qd_knn, _ = QueryDecoupledKNNFactMem.build_from_traces(model, tokenizer, tmpl, traces, center=center)
tau_step0, _ = qd_knn.calibrate_step0_gate(model, tokenizer, tmpl, null_prompts)

# 3. Unified runtime (APC-preserving prefix + sliding Micro-RAG & CRSP slots)
engine = UnifiedCRSPEngine(
    model, tokenizer,
    atomic_memory=micro_rag,
    rule_crsp_by_domain=crsp_modules,
    knn_memory=qd_knn,
    knn_tau_step0=tau_step0,
)
answers, stats = engine.generate(questions, ctx_bundle=long_ctx, fact_mode="atomic_top1")
```

## Full Technical Paper & Figures

- **Paper (Chinese)**: [docs/paper_zh.md](docs/paper_zh.md) (9-section three-scenario manuscript with 18 embedded figures, Tables 1, 2a–2d, 3–17, 18a–18b, 19–23, Algorithms 1–3, Related Work, 76 hyperlinked references, and direct code links)
- **Publication Figures**: [docs/figures/](docs/figures/) (`pfig01`–`pfig18`, 220 DPI; reproduced directly from [`results/`](results/) by [`src/plot_paper_style_figures.py`](src/plot_paper_style_figures.py))

## Paper-to-Code Index

| Paper Section / Artifact | Primary Module(s) | Key Components & Verified Artifacts |
| :--- | :--- | :--- |
| **Sec. 2 (Three-Scenario Framework)** | [`src/universal_crsp.py`](src/universal_crsp.py), [`src/slot_positions.py`](src/slot_positions.py), [`src/virtual_tokens_export.py`](src/virtual_tokens_export.py) | Unified sliding-slot runtime, `Micro-RAG` (Alg. 3), `QD-kNN`, 6 canonical slots, byte-exact `safetensors` virtual-token export & `-1e9` output mask |
| **Sec. 2.2–2.3 (Distillation & KV Core)** | [`src/cspd_core.py`](src/cspd_core.py), [`src/kv_prefix_core.py`](src/kv_prefix_core.py) | Top-$`K`$ forward KL (`RB-CE`), complete-trajectory EOS filtering, response-only `lm_head` projection, Muon optimizer, real-text KV init, 4D causal-mask KV prefix & 4-token Delta patch |
| **Sec. 3.2 (Benchmarks & Data)** | [`src/benchmarks.py`](src/benchmarks.py), [`src/domain_docs_data.py`](src/domain_docs_data.py), [`src/domain_docs_extended.py`](src/domain_docs_extended.py) | MATH / IFEval / IFBench evaluators and 5-domain unseen synthetic private-document benchmarks (`HeliosPay v4.2/v5.0`, `NVX-418`, `Litho-X9`, `GridPulse-9`, `Meridian-C3`) |
| **Sec. 4.1–4.2 (Tables 2a–6, Figs. 2–5)** | [`src/exp1_reproduce_cspd.py`](src/exp1_reproduce_cspd.py), [`src/exp1b_cspd_final.py`](src/exp1b_cspd_final.py), [`src/exp15_second_backbone_and_sglang_serving.py`](src/exp15_second_backbone_and_sglang_serving.py) | 7B–35B recovery (23 pairs), 4-domain continual addition/LOO, OOD retention, `Eurus-2-7B-PRIME` cross-arch, B200 SGLang & live `vLLM 0.34.0` APC multi-tenant scaling |
| **Sec. 4.3–4.4 (Tables 7–17, Figs. 6–15)** | [`src/exp3_cspd_acceleration.py`](src/exp3_cspd_acceleration.py), [`src/exp6_teacherfree_input_sp.py`](src/exp6_teacherfree_input_sp.py), [`src/exp7_context_robust_sp.py`](src/exp7_context_robust_sp.py), [`src/exp8_kv_inversion_and_tf_cr_sp.py`](src/exp8_kv_inversion_and_tf_cr_sp.py), [`src/exp9_multiseed_cr_grpo_and_composition.py`](src/exp9_multiseed_cr_grpo_and_composition.py), [`src/exp9b_postrl_crsp_and_composition.py`](src/exp9b_postrl_crsp_and_composition.py), [`src/exp10_long_context_attenuation_and_composition.py`](src/exp10_long_context_attenuation_and_composition.py), [`src/exp11_injection_order_ablation.py`](src/exp11_injection_order_ablation.py), [`src/exp12_official_cspd_and_eos_upgrade.py`](src/exp12_official_cspd_and_eos_upgrade.py), [`src/exp14_crsp_fixes_and_sensitivity.py`](src/exp14_crsp_fixes_and_sensitivity.py) | Response-side mechanism, `KV-PD` acceleration, 6-slot `CRSP`, Alg. 1 vs. geometric/feature inversion, Alg. 2 aligned-ref 3-seed stability, `0 -> 8192` attenuation, 36-layer causal ablation, all-6 permutations & hyperparameter sensitivity |
| **Sec. 5 (Tables 18a–19, Figs. 16–17)** | [`src/exp2b_doc_nll_cl.py`](src/exp2b_doc_nll_cl.py), [`src/exp4_doc_cl_breakthroughs.py`](src/exp4_doc_cl_breakthroughs.py), [`src/exp5_doc_cl_stress_tests.py`](src/exp5_doc_cl_stress_tests.py), [`src/exp10b_longctx_e2e_and_doc_kvpd.py`](src/exp10b_longctx_e2e_and_doc_kvpd.py), [`src/exp13_microrag_and_longctx_doc_ablation.py`](src/exp13_microrag_and_longctx_doc_ablation.py), [`src/exp16b_converged_universal_eval.py`](src/exp16b_converged_universal_eval.py) | 5-domain private-rule continual learning (0% forgetting vs. LoRA), 2×2 component ablation, 4-token Delta patch, `Micro-RAG`-aware `KV-PD` simultaneous loading & prefix-randomized long-context recovery |
| **Sec. 6 (Tables 20–22, Fig. 18)** | [`src/exp16_model_agnostic_fact_compression.py`](src/exp16_model_agnostic_fact_compression.py), [`src/exp16b_converged_universal_eval.py`](src/exp16b_converged_universal_eval.py) | Four model-agnostic factual compression routes (`Micro-RAG` Top-1/Top-2, Full/Symbolic Card, `Fact-CRSP`, `MemTok`, `kNN` / `QD-kNN`), `0 -> 4096` invariance, `v4.2 -> v5.0` swap & `Qwen2.5-3B-Instruct` cross-arch check |
| **Figures 1–18** | [`src/plot_paper_style_figures.py`](src/plot_paper_style_figures.py) | Reproduces all 18 publication figures (`docs/figures/pfig01..pfig18.png`) directly from [`results/`](results/) |
| **CPU Unit Tests** | [`tests/test_alignment_and_core.py`](tests/test_alignment_and_core.py), [`tests/test_universal_crsp.py`](tests/test_universal_crsp.py) | 11 pure-CPU contract tests covering canonical slots, causal alignment, complete-EOS gating, `safetensors` export, APC prefix immutability, `Micro-RAG` routing/hot-swap, and `QD-kNN` null-centering + long-context invariance |

## Quick CPU Verification

```bash
python -m unittest discover -s tests -v
```
