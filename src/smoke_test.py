import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
if Path("/content/cspd").is_dir():
    sys.path.append("/content/cspd")

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from cspd_core import (
    get_qwen_template_tokens,
    init_soft_prompt_from_vocab,
    build_soft_prompt_inputs,
    compute_response_logprobs,
    length_normalized_nll_loss,
    MuonSoftPrompt,
)
from benchmarks import batch_generate_with_soft_prompts
from device_backend import (
    load_model_on_device,
    memory_allocated,
    resolve_device,
)

t0 = time.time()
MODEL_ID = os.getenv("CRSP_MODEL_ID", "Jackwang111/M2RL-SFT")
device = resolve_device()
print(f"Loading tokenizer & model {MODEL_ID}...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = load_model_on_device(AutoModelForCausalLM, MODEL_ID, device)
model_dtype = model.get_input_embeddings().weight.dtype
model.eval()
for p in model.parameters():
    p.requires_grad = False
print(
    f"Loaded in {time.time() - t0:.1f}s | device={device} | "
    f"allocated={memory_allocated(device) / 1e9:.2f} GB"
)

# 1. Test soft prompt forward, backward, and optimizer update.
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
tmpl = get_qwen_template_tokens(tok)
sp = init_soft_prompt_from_vocab(model.get_input_embeddings().weight, num_vectors=64, seed=42)
opt = MuonSoftPrompt([sp], lr=0.03) if device.type == "cuda" else torch.optim.AdamW([sp], lr=0.006)

q_ids = tok.encode("What is 17 * 23?", add_special_tokens=False)
r_ids = tok.encode("<think>\n17*20=340, 17*3=51, 340+51=391.\n</think>\n\\boxed{391}<|im_end|>\n", add_special_tokens=False)
emb, labels, spans = build_soft_prompt_inputs(
    model.get_input_embeddings(), tmpl, [sp], q_ids, r_ids, device=device, model_dtype=model_dtype
)
model.train()
out = model(inputs_embeds=emb, use_cache=False)
loss = length_normalized_nll_loss(out.logits, labels)
loss.backward()
if sp.grad is None or not torch.isfinite(sp.grad).all() or not torch.isfinite(loss):
    raise RuntimeError("Soft-prompt training produced a missing or non-finite gradient or loss")
gnorm = sp.grad.norm().item()
before = sp.detach().clone()
opt.step()
if gnorm == 0 or torch.equal(before, sp) or any(p.grad is not None for p in model.parameters()):
    raise RuntimeError("Expected a non-zero update to the soft prompt only")
opt.zero_grad()
print(f"Train sanity OK | loss={loss.item():.4f} | grad_norm={gnorm:.4f} | spans={spans}")

# 2. Test 4D attention pathway masking (Eq. 6)
model.gradient_checkpointing_disable()
model.eval()
for mode in ["full", "response_only", "input_only", "blocked"]:
    lp, _ = compute_response_logprobs(
        model, model.get_input_embeddings(), tmpl, [sp.detach()], q_ids, r_ids, attention_mode=mode
    )
    print(f"  attn_mode={mode:14s} | mean_logp={lp.max(dim=-1).values.mean().item():.4f}")

# 3. Test left-padded batched generation vs batch=1 greedy match
qs = ["What is 12 + 35? Give only the final number.", "Compute 9 * 8 and state the exact answer briefly."]
g_b1 = [batch_generate_with_soft_prompts(model, tok, tmpl, [q], [sp.detach()], batch_size=1, max_new_tokens=64, temperature=0.0, enable_thinking=False)[0] for q in qs]
g_b2 = batch_generate_with_soft_prompts(model, tok, tmpl, qs, [sp.detach()], batch_size=2, max_new_tokens=64, temperature=0.0, enable_thinking=False)
print("Batch=1 vs Batch=2 match:", [a == b for a, b in zip(g_b1, g_b2)])
for i in range(2):
    print(f"  Q{i} b1={g_b1[i][:80]!r} | b2={g_b2[i][:80]!r}")

# 4. Check public HF datasets availability
print("\n=== Checking HF datasets ===")
for name, split in [
    ("HuggingFaceH4/MATH-500", "test"),
    ("google/IFEval", "train"),
    ("DigitalLearningGmbH/MATH-lighteval", "train"),
    ("Maxwell-Jia/AIME_2024", "train"),
]:
    try:
        ds = load_dataset(name, split=split)
        print(f"  OK: {name} [{split}] -> {len(ds)} rows | cols={ds.column_names}")
    except Exception as e:
        print(f"  FAIL: {name} [{split}] -> {type(e).__name__}: {str(e)[:120]}")
