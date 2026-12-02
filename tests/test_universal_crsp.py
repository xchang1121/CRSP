"""CPU unit tests for the converged U-CRSP library (`src/universal_crsp.py`)."""

import sys
import pathlib
import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from universal_crsp import (
    AtomicPreQueryMemory,
    FrozenBackboneHybridIndex,
    QueryDecoupledKNNFactMem,
    UnifiedCRSPEngine,
    UniversalChatTemplate,
    UniversalPreQueryComposer,
    compute_null_hidden_center,
)


class _DummyTokenizer:
    def __init__(self, with_think: bool = True):
        self.with_think = with_think
        self.vocab = {"<pad>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
        self.rev = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.unk_token_id = 999

    def _tok_id(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            self.vocab[tok] = idx
            self.rev[idx] = tok
        return self.vocab[tok]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        s = ""
        for m in msgs:
            s += f"<|im_start|> {m['role']} {m['content']} <|im_end|> "
        if add_generation_prompt:
            s += "<|im_start|> assistant "
        return s

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self._tok_id(t) for t in text.strip().split() if t]

    def decode(self, ids, skip_special_tokens: bool = True):
        skip = {0, 1, 2} if skip_special_tokens else set()
        return " ".join(self.rev.get(int(i), f"t{int(i)}") for i in ids if int(i) not in skip)

    def convert_tokens_to_ids(self, tok: str):
        if tok == "<think>" and not self.with_think:
            return self.unk_token_id
        return self.vocab.get(tok, self.unk_token_id)


class _DummyOut:
    def __init__(self, hidden, pkv=None):
        self.last_hidden_state = hidden
        self.past_key_values = pkv


class _DummyBackbone(nn.Module):
    def __init__(self, embed: nn.Embedding):
        super().__init__()
        self.embed = embed

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache=False):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        # Context-sensitive residual state simulating real autoregressive hidden state
        if past_key_values is not None:
            prev_sum, prev_n = past_key_values
        else:
            prev_sum = torch.zeros_like(x[:, :1, :])
            prev_n = 0
        # Cumulative mean of embeddings + current embedding so last token depends on full prefix
        B, T, D = x.shape
        out = torch.empty_like(x)
        cur_sum = prev_sum
        cur_n = prev_n
        for t in range(T):
            cur_sum = cur_sum + x[:, t : t + 1, :]
            cur_n += 1
            out[:, t : t + 1, :] = 0.7 * x[:, t : t + 1, :] + 0.3 * (cur_sum / cur_n)
        return _DummyOut(out, pkv=(cur_sum.detach(), cur_n) if use_cache else None)


class _DummyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        torch.manual_seed(0)
        nn.init.normal_(self.embed.weight, std=0.05)
        self.model = _DummyBackbone(self.embed)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.config = type("Cfg", (), {"hidden_size": hidden_size, "use_cache": True})()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def generate(self, input_ids=None, inputs_embeds=None, attention_mask=None, max_new_tokens=4, **kw):
        B = input_ids.size(0) if input_ids is not None else inputs_embeds.size(0)
        new_toks = torch.full((B, 2), 10, dtype=torch.long)
        if input_ids is not None:
            return torch.cat([input_ids, new_toks], dim=1)
        return new_toks


class TestUniversalCRSP(unittest.TestCase):
    def test_chat_template_autodetect(self):
        tok_think = _DummyTokenizer(with_think=True)
        tmpl1 = UniversalChatTemplate.from_tokenizer(tok_think)
        self.assertTrue(len(tmpl1.no_think_ids) > 0)
        self.assertTrue(len(tmpl1.user_open) > 0)

        tok_plain = _DummyTokenizer(with_think=False)
        tmpl2 = UniversalChatTemplate.from_tokenizer(tok_plain)
        self.assertEqual(tmpl2.no_think_ids, [])

    def test_atomic_memory_routing_and_hot_swap(self):
        def fake_embed(text: str) -> torch.Tensor:
            v = torch.zeros(16)
            for w in text.lower().split():
                v[hash(w) % 16] += 1.0
            return F.normalize(v + 1e-3, dim=-1)

        mem = AtomicPreQueryMemory(
            embed_fn=fake_embed,
            domain_descriptors={
                "A": "HeliosPay v4.2 daily settlement cutoff reserve buffer SGT",
                "B": "NVX-418 clinical trial Celviranib half-life biomarker",
            },
            atomic_facts_by_domain={
                "A": [
                    ("HeliosPay daily settlement cutoff SGT", "HeliosPay v4.2 Cutoff: 16:40 SGT."),
                    ("HeliosPay reserve buffer percentage", "HeliosPay v4.2 Reserve: 14.5%."),
                ],
                "B": [
                    ("NVX-418 generic name Celviranib", "NVX-418 Generic: Celviranib."),
                ],
            },
            ood_threshold=0.22,
        )
        dom, txt, _ = mem.retrieve_prequery_text("What is HeliosPay daily settlement cutoff SGT?", top_k=1)
        self.assertEqual(dom, "A")
        self.assertIn("16:40 SGT", txt)

        # OOD abstention
        dom_ood, txt_ood, _ = mem.retrieve_prequery_text("Explain photosynthesis in green plants", top_k=1)
        self.assertIsNone(dom_ood)
        self.assertEqual(txt_ood, "")

        # Instant 0-gradient version hot-swap (v4.2 -> v5.0): zero stale v4.2 leakage!
        mem.upsert_domain(
            "A",
            "HeliosPay v5.0 daily settlement cutoff reserve buffer SGT",
            [("HeliosPay daily settlement cutoff SGT", "HeliosPay v5.0 Cutoff: 17:15 SGT.")],
        )
        dom2, txt2, _ = mem.retrieve_prequery_text("What is HeliosPay daily settlement cutoff SGT?", top_k=1)
        self.assertEqual(dom2, "A")
        self.assertIn("17:15 SGT", txt2)
        self.assertNotIn("16:40", txt2)

    def test_prequery_composer_preserves_apc_prefix_and_backprop(self):
        tok = _DummyTokenizer(with_think=False)
        model = _DummyCausalLM(vocab_size=256, hidden_size=32)
        tmpl = UniversalChatTemplate.from_tokenizer(tok)
        comp = UniversalPreQueryComposer(model, tmpl)

        ctx = {
            "sys_text_ids": tok.encode("enterprise system prompt"),
            "history_turns_ids": [(tok.encode("prev question"), tok.encode("prev answer"))],
            "rag_ids": tok.encode("long unrelated archive document"),
        }
        q_ids = tok.encode("HeliosPay cutoff time?")
        r_ids = tok.encode("16:40 SGT") + tmpl.im_end
        sp_pre = nn.Parameter(torch.randn(4, 32) * 0.02)
        sp_post = nn.Parameter(torch.randn(3, 32) * 0.02)

        pids, ef, lbl = comp.build(
            q_ids, r_ids=r_ids, ctx_bundle=ctx,
            prequery_text_ids=tok.encode("[Fact] 16:40 SGT"),
            prequery_sps=[sp_pre], postquery_sps=[sp_post],
        )
        self.assertIsNone(pids)
        self.assertEqual(ef.shape[0], 1)
        self.assertEqual(lbl.shape, (1, ef.shape[1]))
        # Loss backpropagates cleanly to both PreQuery and PostQuery virtual tokens
        out = model.model(inputs_embeds=ef).last_hidden_state
        loss = out.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(sp_pre.grad)
        self.assertIsNotNone(sp_post.grad)
        self.assertGreater(float(sp_pre.grad.abs().sum()), 0.0)
        self.assertGreater(float(sp_post.grad.abs().sum()), 0.0)

        # Verify Start prefix tokens match pure-text build bit-for-bit (100% APC shareable!)
        p_ids_bare, _, _ = comp.build(q_ids, ctx_bundle=ctx)
        prefix_len = len(tmpl.sys_open) + len(ctx["sys_text_ids"]) + len(tmpl.im_end)
        e_bare_prefix = model.get_input_embeddings()(torch.tensor(p_ids_bare[:prefix_len]))
        self.assertTrue(torch.allclose(ef[0, :prefix_len].detach(), e_bare_prefix, atol=1e-6))

    def test_qd_knn_step0_gate_and_longctx_invariance(self):
        tok = _DummyTokenizer(with_think=False)
        model = _DummyCausalLM(vocab_size=256, hidden_size=32)
        tmpl = UniversalChatTemplate.from_tokenizer(tok)
        comp = UniversalPreQueryComposer(model, tmpl)

        # Build 1-fact datastore with null-centered anisotropy removal (removes shared assistant-token bias)
        null_prompts = [
            "Describe ocean tides briefly",
            "What causes lightning storms?",
            "Summarize basic geometry rules",
        ]
        center = compute_null_hidden_center(model, tok, tmpl, null_prompts)
        traces = [
            {"q_text": "HeliosPay cutoff time?", "r_text": "16:40 SGT"},
            {"q_text": "HeliosPay daily settlement cutoff?", "r_text": "16:40 SGT"},
        ]
        knn, meta = QueryDecoupledKNNFactMem.build_from_traces(model, tok, tmpl, traces, center=center)
        self.assertEqual(meta["num_step0_entries"], 2)
        tau_cal, cal_info = knn.calibrate_step0_gate(model, tok, tmpl, null_prompts, margin=0.05)
        self.assertLess(cal_info["null_max"], 0.90)

        # In-domain query at L=0 vs with huge preceding history must yield IDENTICAL step-0 similarity!
        long_ctx = {"target_len": 128, "rag_ids": tok.encode(" ".join(f"noise{i}" for i in range(60)))}
        out0, st0 = knn.generate(model, tok, tmpl, ["HeliosPay cutoff time?"], comp, ctx_bundle=None, tau_step0=tau_cal, max_new_tokens=3)
        outL, stL = knn.generate(model, tok, tmpl, ["HeliosPay cutoff time?"], comp, ctx_bundle=long_ctx, tau_step0=tau_cal, max_new_tokens=3)
        self.assertAlmostEqual(st0["mean_step0_sim"], stL["mean_step0_sim"], places=5)
        self.assertEqual(st0["episode_trigger_rate_pct"], 100.0)
        self.assertEqual(stL["episode_trigger_rate_pct"], 100.0)
        self.assertEqual(out0[0], outL[0])
        self.assertIn("16:40", outL[0])

        # Calibrated step-0 gate suppresses OOD completely (0% episode trigger!)
        _, st_ood = knn.generate(model, tok, tmpl, ["completely unrelated botany question"], comp, tau_step0=tau_cal, max_new_tokens=3)
        self.assertEqual(st_ood["episode_trigger_rate_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
