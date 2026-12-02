# U-CRSP: Universal Context-Robust Modular Injection for Frozen LLMs

Unified library, experimental suites, verified JSON artifacts, 18 publication figures, CPU contract unit tests, and full technical manuscript for **`U-CRSP`** — an architecture-agnostic sliding-slot modular injection framework for strictly frozen large language models.

## Converged Architecture (`U-CRSP`)

`U-CRSP` ([`src/universal_crsp.py`](src/universal_crsp.py)) preserves the entire preceding prefix (`[System | Multi-Turn History | Long Archive]`) untouched at sequence start for **100% cross-tenant Automatic Prefix Caching (APC)**, while placing modular capabilities in a query-local sliding zone:

1. **Procedural Strategy & Behavior Channel (`CRSP @ PreQuery / PostQuery`)**: Low-RMS layer-0 virtual tokens trained with multi-slot context randomization, cross-context output consistency ($`\mathcal{L}_{\text{inv}}`$), and symmetric non-target output preservation ($`\mathcal{L}_{\text{null}}`$). Supports Split-Slot composition (reasoning at `pre_query`, format constraints at `post_query`) and two teacher-free/archive construction paths:
   - **Algorithm 1 (`KV-Inv-CRSP`)**: Pure output-distribution inverse distillation from a fast layerwise `KV-PD` proxy without needing the original RL teacher.
   - **Algorithm 2 (`Two-Stage TF-CRSP`)**: Base-KL-constrained multi-slot self-bootstrap warm-start followed by aligned-reference multi-slot online GRPO using only a programmatic verifier.
2. **Model-Agnostic Factual & Private Knowledge Channel**:
   - **Primary Factual Layer (`Atomic-PreQuery`)**: Zero-external-embedder, zero-training hybrid index built directly on the frozen backbone's hidden states, injecting Top-1 (~23.5 tok; **6.6×** shorter than full constant cards, **~25×** shorter than full manuals) right before the user query — achieving **90.33%** 5-domain unseen paraphrased factual accuracy (+11.66 pp over full cards), **100.0%** OOD rejection, instant zero-stale hot-swaps, and **100.0%** at `L=4096` on `Qwen2.5-3B-Instruct`.
   - **Zero-Input-Token Fallback (`QD-kNN-FactMem`)**: Zero text tokens, zero virtual tokens, zero gradient steps — combines null-centered anisotropy removal, a decoupled bare-query shadow stream (~20 tok), and a calibrated Step-0 Episode Gate to achieve **0.0 pp decay across `0 → 4096`** on both `Qwen3-4B` and `Qwen2.5-3B-Instruct` (3.0× higher than vanilla `kNN` at 4k) while restoring unrouted global 5-domain OOD rejection from 4.17% to **83.33% (+79.2 pp)**.
   - **Private Multi-Condition Rules (`Auto-Routed PreQuery-Atomic-Aware KV-PD` + 4-Token Delta Patch)**: Places atomic facts at `pre_query` during `KV-PD` training so rules and atomic facts co-load simultaneously without intent splitting (**54.17%** rules, +20.87 pp over system-card-aware `KV-PD` with 6.8× less text), with 4-token incremental version patches (`v4.2 -> v5.0`, 0.0% stale error) and prefix-randomized long-context recovery.
3. **Non-Invasive Serving Export**: Byte-exact virtual-token export to `safetensors` (`0.000000` max logit diff) with mandatory $`-10^9`$ decoding mask for tied-embedding models, delivering **99.64% vs. 0.0%** prefix cache hit rate, **16.0×–16.3×** TTFT speedup, and **9.0×–13.5×** throughput speedup in live `vLLM 0.34.0` (`N=16..32` concurrent tenants, 0 leaked tokens).

## Quick Usage (`src/universal_crsp.py`)

```python
from universal_crsp import (
    AtomicPreQueryMemory,
    QueryDecoupledKNNFactMem,
    UnifiedCRSPEngine,
    UniversalChatTemplate,
    compute_null_hidden_center,
)

# 1. Zero-external-embedder Atomic-PreQuery factual index (~24 tok/query, 0 training)
embed_fn = AtomicPreQueryMemory.make_backbone_embed_fn(model, tokenizer)
atomic_mem = AtomicPreQueryMemory(embed_fn, domain_descriptors, atomic_facts_by_domain)

# 2. Optional 0-input-token fallback (QD-kNN-FactMem, 0 text, 0 virtual tokens, 0 gradients)
tmpl = UniversalChatTemplate.from_tokenizer(tokenizer)
center = compute_null_hidden_center(model, tokenizer, tmpl, null_prompts)
knn_mem, _ = QueryDecoupledKNNFactMem.build_from_traces(model, tokenizer, tmpl, traces, center=center)
tau_step0, _ = knn_mem.calibrate_step0_gate(model, tokenizer, tmpl, null_prompts)

# 3. Unified inference engine (APC-preserving prefix + sliding PreQuery/PostQuery slots)
engine = UnifiedCRSPEngine(
    model, tokenizer,
    atomic_memory=atomic_mem,
    rule_crsp_by_domain=rule_crsp_modules,  # optional sliding layer-0 CRSP experts
    knn_memory=knn_mem,
    knn_tau_step0=tau_step0,
)
answers, stats = engine.generate(questions, ctx_bundle=long_ctx, fact_mode="atomic_top1")
```

## Full Technical Paper & Figures

- **Paper (Chinese)**: [docs/paper_zh.md](docs/paper_zh.md) (9-section unified-framework + component-ablation paper with 18 embedded figures, Tables 1a–1d, 2–17, 18a–18b, 19–22, Algorithms 1 & 2, Related Work, 76 hyperlinked references, and direct code links)
- **Publication Figures**: [docs/figures/](docs/figures/) (`pfig01`–`pfig18`, 220 DPI; reproduced directly from [`results/`](results/) by [`src/plot_paper_style_figures.py`](src/plot_paper_style_figures.py))

## Paper-to-Code Index

| Paper Section / Artifact | Primary Module(s) | Key Components & Verified Artifacts |
| :--- | :--- | :--- |
| **Sec. 2 (`U-CRSP` Primary Framework)** | [`src/universal_crsp.py`](src/universal_crsp.py), [`src/slot_positions.py`](src/slot_positions.py), [`src/virtual_tokens_export.py`](src/virtual_tokens_export.py) | `UniversalChatTemplate`, `FrozenBackboneHybridIndex`, `AtomicPreQueryMemory`, `QueryDecoupledKNNFactMem`, `UniversalPreQueryComposer`, `UnifiedCRSPEngine`, 6 canonical slots, byte-exact `safetensors` export & `-1e9` mask |
| **Sec. 2.3 (Distillation & KV Core)** | [`src/cspd_core.py`](src/cspd_core.py), [`src/kv_prefix_core.py`](src/kv_prefix_core.py) | Top-$`K`$ forward KL (`RB-CE`), complete-trajectory EOS filtering, response-only `lm_head` projection, Muon optimizer, real-text KV init, explicit 4D causal-mask KV prefix & 4-token Delta patch |
| **Sec. 3.2 (Benchmarks & Data)** | [`src/benchmarks.py`](src/benchmarks.py), [`src/domain_docs_data.py`](src/domain_docs_data.py), [`src/domain_docs_extended.py`](src/domain_docs_extended.py) | MATH / IFEval / IFBench evaluators and 5-domain unseen synthetic private-document benchmarks (`HeliosPay v4.2/v5.0`, `NVX-418`, `Litho-X9`, `GridPulse-9`, `Meridian-C3`) |
| **Sec. 4.1 (Tables 1a–1d, 2–3, Figs. 2–4)** | [`src/exp1_reproduce_cspd.py`](src/exp1_reproduce_cspd.py), [`src/exp1b_cspd_final.py`](src/exp1b_cspd_final.py) | 7B–35B single-expert recovery (23 pairs), 4-domain continual addition/LOO, 6 OOD benchmarks, B200 SGLang throughput |
| **Sec. 4.2–4.3 (Tables 4–6, Fig. 5)** | [`src/exp15_second_backbone_and_sglang_serving.py`](src/exp15_second_backbone_and_sglang_serving.py), [`src/exp16b_converged_universal_eval.py`](src/exp16b_converged_universal_eval.py) | Cross-architecture generalization (`Eurus-2-7B-PRIME` 7.62B non-tied & `Qwen2.5-3B-Instruct`), response-only projection, export parity, and live `vLLM 0.34.0` multi-tenant APC scaling (`N=4..32`) |
| **Sec. 5.1 (Tables 7–10, Figs. 6–9)** | [`src/exp3_cspd_acceleration.py`](src/exp3_cspd_acceleration.py), [`src/exp6_teacherfree_input_sp.py`](src/exp6_teacherfree_input_sp.py), [`src/exp7_context_robust_sp.py`](src/exp7_context_robust_sp.py), [`src/exp8_kv_inversion_and_tf_cr_sp.py`](src/exp8_kv_inversion_and_tf_cr_sp.py), [`src/exp9_multiseed_cr_grpo_and_composition.py`](src/exp9_multiseed_cr_grpo_and_composition.py), [`src/exp14_crsp_fixes_and_sensitivity.py`](src/exp14_crsp_fixes_and_sensitivity.py) | Response-side attention mechanism, `KV-PD` 2.71× speedup, 6-slot `CRSP` benchmark, Alg. 1 vs. geometric/feature inversion, Alg. 2 aligned-reference 3-seed stability, `IFBench N=64` & 420-tok retrieval noise |
| **Sec. 5.2–5.3 (Tables 11–17, Figs. 10–15)** | [`src/exp9b_postrl_crsp_and_composition.py`](src/exp9b_postrl_crsp_and_composition.py), [`src/exp10_long_context_attenuation_and_composition.py`](src/exp10_long_context_attenuation_and_composition.py), [`src/exp10c_fast_4096_e2e.py`](src/exp10c_fast_4096_e2e.py), [`src/exp11_injection_order_ablation.py`](src/exp11_injection_order_ablation.py), [`src/exp12_official_cspd_and_eos_upgrade.py`](src/exp12_official_cspd_and_eos_upgrade.py), [`src/exp14_crsp_fixes_and_sensitivity.py`](src/exp14_crsp_fixes_and_sensitivity.py) | `0 -> 8192` attenuation & same-weight isolation, 36-layer cumulative causal ablation, complete-trajectory EOS upgrade, 3-expert split-slot & all-6-permutations (`L=0/4096`), $`\rho_{\max}`$/$`\lambda_{\text{null}}`$ sensitivity |
| **Sec. 6.1 (Tables 18a–18b, Figs. 16–17)** | [`src/exp2b_doc_nll_cl.py`](src/exp2b_doc_nll_cl.py), [`src/exp4_doc_cl_breakthroughs.py`](src/exp4_doc_cl_breakthroughs.py), [`src/exp5_doc_cl_stress_tests.py`](src/exp5_doc_cl_stress_tests.py), [`src/exp13_microrag_and_longctx_doc_ablation.py`](src/exp13_microrag_and_longctx_doc_ablation.py) | 5-domain private-doc CL (0.0% forgetting vs. LoRA), 2×2 `Micro-RAG` ablation, full-doc RAG latency control, length scaling & 4-token Delta patch |
| **Sec. 6.2–6.3 (Tables 19–21, Fig. 18)** | [`src/exp16_model_agnostic_fact_compression.py`](src/exp16_model_agnostic_fact_compression.py), [`src/exp16b_converged_universal_eval.py`](src/exp16b_converged_universal_eval.py), [`src/exp10b_longctx_e2e_and_doc_kvpd.py`](src/exp10b_longctx_e2e_and_doc_kvpd.py) | 4 model-agnostic factual routes (`Atomic-PreQuery`, `Symbolic Card`, `Fact-CRSP Bank`, `MemTok-Compressor`, `kNN-FactMem`), converged `QD-kNN-FactMem` (`0 -> 4096` zero decay + Step-0 OOD gate), `PreQuery-Atomic-Aware KV-PD` & prefix-randomized `KV-PD` |
| **Figures 1–18** | [`src/plot_paper_style_figures.py`](src/plot_paper_style_figures.py) | Reproduces all 18 publication figures (`docs/figures/pfig01..pfig18.png`) directly from [`results/`](results/) |
| **CPU Unit Tests** | [`tests/test_alignment_and_core.py`](tests/test_alignment_and_core.py), [`tests/test_universal_crsp.py`](tests/test_universal_crsp.py) | 11 pure-CPU contract tests covering canonical slots, causal alignment, complete-EOS gating, `safetensors` export, APC prefix immutability, `AtomicPreQueryMemory` routing/hot-swap, and `QD-kNN-FactMem` null-centering + long-context invariance |

## Quick CPU Verification

```bash
python -m unittest discover -s tests -v
```
