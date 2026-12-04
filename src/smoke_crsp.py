"""Exercise the six CRSP regimes using a local Qwen checkpoint."""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cspd_core import get_qwen_template_tokens, length_normalized_nll_loss
from device_backend import load_model_on_device, resolve_device
from exp7_context_robust_sp import (
    IF_TASK_INST,
    build_regime_inputs,
    clamp_sp_rms_,
    init_anchored_sp,
)


def main():
    model_id = os.getenv("CRSP_MODEL_ID")
    if not model_id:
        raise SystemExit("Set CRSP_MODEL_ID to the local Qwen checkpoint to run this smoke test")
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = load_model_on_device(AutoModelForCausalLM, model_id, device, local_files_only=True)
    model.requires_grad_(False)
    embeddings = model.get_input_embeddings()
    dtype = embeddings.weight.dtype
    template = get_qwen_template_tokens(tokenizer)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    context = {
        "persona_ids": encode("You are a concise assistant."),
        "history_ids": [(encode("What is 2 + 2?"), encode("4"))],
        "rag_ids": (encode("Retrieved note. Use arithmetic.") * 1024)[:1024],
    }
    question = encode("Give only the number: 3 + 4.")
    response = encode("7") + template.im_end
    prompt = init_anchored_sp(embeddings, tokenizer, IF_TASK_INST, num_vectors=64)
    optimizer = torch.optim.AdamW([prompt], lr=0.006)
    regimes = {
        "Start_Clean": "sp_sys_start",
        "PostSys_Persona": "sp_sys_end",
        "PreQuery_MultiTurn": "sp_pre_query",
        "PostRAG_Doc": "sp_pre_query",
        "PostQuery_Suffix": "sp_post_query",
        "LongOffset_1000": "sp_pre_query",
    }
    for regime, span_name in regimes.items():
        model.train()
        optimizer.zero_grad()
        inputs, labels, spans = build_regime_inputs(
            embeddings, template, tokenizer, regime, [prompt], question, response,
            context, device, dtype,
        )
        start, end = spans[span_name]
        question_start, question_end = spans["question"]
        correct_position = start == question_end if span_name == "sp_post_query" else end <= question_start
        if (not correct_position or end - start != prompt.size(0)
                or labels[labels != -100].tolist() != response
                or not (labels[:, start:end] == -100).all()):
            raise RuntimeError(f"Unexpected position or response labels for {regime}")
        if regime == "PostSys_Persona" and start != spans["sys_text"][1]:
            raise RuntimeError("Post-system prompt must follow the persona")
        if regime in {"PostRAG_Doc", "LongOffset_1000"} and start != spans["rag"][1]:
            raise RuntimeError(f"{regime} prompt must follow the retrieved text")
        if regime == "LongOffset_1000" and start < 1000:
            raise RuntimeError("Long-offset prompt must follow at least 1000 tokens")

        logits = model(inputs_embeds=inputs, use_cache=False).logits
        loss = length_normalized_nll_loss(logits, labels)
        loss.backward()
        grad = prompt.grad
        if grad is None or not torch.isfinite(grad).all() or not torch.isfinite(loss) or grad.norm().item() == 0:
            raise RuntimeError(f"Invalid prompt gradient or loss for {regime}")
        before = prompt.detach().clone()
        optimizer.step()
        if torch.equal(before, prompt) or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError(f"Expected only the soft prompt to update for {regime}")
        clamp_sp_rms_(prompt)
        del logits

        model.eval()
        with torch.no_grad():
            prefix, _, _ = build_regime_inputs(
                embeddings, template, tokenizer, regime, [prompt], question, None,
                context, device, dtype,
            )
            output = model.generate(
                inputs_embeds=prefix,
                attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=device),
                do_sample=False, max_new_tokens=4, use_cache=True,
            )
        if output.numel() == 0:
            raise RuntimeError(f"No generated tokens for {regime}")
        print(f"{regime} passed on {device} | loss={loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
