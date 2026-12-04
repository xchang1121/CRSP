"""Smoke test for differentiable KV prefixes and batched generation."""
import os
import sys
import time
from pathlib import Path
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cspd_core import get_qwen_template_tokens, length_normalized_nll_loss
from kv_prefix_core import (
    LayerwiseMuonKV,
    batch_generate_with_kv_prefixes,
    build_chat_ids_for_kv,
    forward_with_kv_prefix,
    forward_backbone_with_kv_prefix,
    init_kv_prefix_from_tokens,
)
from device_backend import (
    load_model_on_device,
    max_memory_allocated,
    reset_peak_memory_stats,
    resolve_device,
    synchronize,
)

t0 = time.time()
mid = os.getenv("CRSP_MODEL_ID", "Jackwang111/M2RL-SFT")
device = resolve_device()
tok = AutoTokenizer.from_pretrained(mid)
tmpl = get_qwen_template_tokens(tok)
model = load_model_on_device(AutoModelForCausalLM, mid, device)
for p in model.parameters():
    p.requires_grad = False
model.eval()
print(f"Loaded {mid} in {time.time()-t0:.1f}s", flush=True)

init_ids = tok.encode("HeliosPay v4.2 Cross-Border Wire Settlement Policy cutoff 16:40 SGT.", add_special_tokens=False)

# An untrained cache from real tokens must behave like those tokens in the input.
with torch.no_grad():
    probe_prefix = init_ids[:8]
    probe_suffix = torch.tensor(
        [tok.encode("What is 2 + 2?", add_special_tokens=False)], device=device
    )
    probe_kv = init_kv_prefix_from_tokens(model, probe_prefix, num_kv_tokens=len(probe_prefix))
    prefix_ids = torch.tensor([probe_prefix], device=device)
    joined = torch.cat([prefix_ids, probe_suffix], dim=1)
    full_logits = model(input_ids=joined, use_cache=False).logits[:, len(probe_prefix):].float().cpu()
    native_cache = model(input_ids=prefix_ids, use_cache=True).past_key_values
    native_logits = model(
        input_ids=probe_suffix, past_key_values=native_cache, use_cache=True,
    ).logits
    actual = forward_with_kv_prefix(model, probe_suffix, torch.ones_like(probe_suffix), [probe_kv]).logits
    tolerance = 1e-4 if actual.dtype == torch.float32 else 0.125 if actual.dtype == torch.bfloat16 else 0.025
    padded = torch.cat((probe_suffix, probe_suffix[:, :1]), dim=1)
    padded_mask = torch.ones_like(padded)
    padded_mask[:, -1] = 0
    standard = forward_with_kv_prefix(model, padded, padded_mask, [probe_kv]).logits[:, :-1]
    hidden = forward_backbone_with_kv_prefix(model, padded, padded_mask, [probe_kv])
    projected = model.lm_head(hidden)[:, :-1]
    torch.testing.assert_close(projected, standard, atol=tolerance, rtol=tolerance / 4)
    print(f"KV backbone projection | max_abs={(projected - standard).abs().max().item():.6g}", flush=True)
    actual_logits = actual.float().cpu()
    native_logits = native_logits.float().cpu()
    # Compare two forwards with the same prefill boundary. BF16 rounding can
    # differ between one full forward and separate prefix and suffix forwards.
    torch.testing.assert_close(
        actual_logits, native_logits, atol=tolerance, rtol=tolerance / 4,
    )
    print(
        f"KV prefix parity | injected vs native max_abs={(actual_logits - native_logits).abs().max().item():.6g}"
        f" | native vs full max_abs={(native_logits - full_logits).abs().max().item():.6g}",
        flush=True,
    )
    del probe_kv, native_cache, actual, actual_logits, native_logits, full_logits

kv = init_kv_prefix_from_tokens(model, init_ids, num_kv_tokens=16)
print(f"KV shape={tuple(kv.shape)} | params={kv.numel():,} | rms={kv.pow(2).mean().sqrt().item():.4f}", flush=True)

# Verify forward + backward WITHOUT gradient checkpointing at realistic B=2, T=768!
reset_peak_memory_stats(device)
q_ids = tok.encode("What is 2 + 2?", add_special_tokens=False)
r_ids = tok.encode("The answer is 4. " * 120, add_special_tokens=False)[:700] + tmpl.im_end
nt_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
full_ids, labels = build_chat_ids_for_kv(tmpl, q_ids, r_ids, None, False, nt_ids)
inp = torch.tensor([full_ids, full_ids], device=device)
mask = torch.ones_like(inp)
lbl = torch.tensor([labels, labels], device=device)

synchronize(device)
t1 = time.perf_counter()
hidden = forward_backbone_with_kv_prefix(model, inp, mask, [kv])
loss = length_normalized_nll_loss(model.lm_head(hidden), lbl)
loss.backward()
synchronize(device)
if kv.grad is None or not torch.isfinite(kv.grad).all() or not torch.isfinite(loss):
    raise RuntimeError("KV-PD training produced a missing or non-finite gradient or loss")
grad_norm = kv.grad.norm().item()
peak_gb = max_memory_allocated(device) / 1e9
print(f"No-GC B=2 T={inp.size(1)} | loss={loss.item():.4f} | kv.grad norm={grad_norm:.4f} | "
      f"peak_allocated={peak_gb:.2f}GB | step_time={time.perf_counter()-t1:.2f}s", flush=True)

# Check the AdamW path first on NPU and keep the existing CUDA Muon check.
opt = LayerwiseMuonKV([kv], lr=0.05) if device.type == "cuda" else torch.optim.AdamW([kv], lr=0.025)
before = kv.detach().clone()
opt.step()
if (kv.grad[:, 0].norm().item() == 0 or kv.grad[:, 1].norm().item() == 0
        or torch.equal(before, kv) or any(p.grad is not None for p in model.parameters())):
    raise RuntimeError("Expected a non-zero update to the KV prefix only")
opt.zero_grad()
del hidden, loss

# Verify batched generate with 1 and 2 concatenated KV prefixes!
outs1 = batch_generate_with_kv_prefixes(model, tok, tmpl, ["What is the capital of France?", "What is 7 * 8?"], [kv], batch_size=2, max_new_tokens=32, enable_thinking=False)
outs2 = batch_generate_with_kv_prefixes(model, tok, tmpl, ["What is the capital of France?"], [kv, kv], batch_size=1, max_new_tokens=32, enable_thinking=False)
print("Gen 1-KV:", outs1, flush=True)
print("Gen 2-KV:", outs2, flush=True)
print("=== KV SMOKE TEST PASSED ===", flush=True)
