# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for macOS GraniteMoe model parity with HuggingFace."""

import torch
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeConfig
from transformers.models.granitemoe.modeling_granitemoe import (
    GraniteMoeForCausalLM as HFGraniteMoeForCausalLM,
)

from coreai_models.models.macos.granite_moe import GraniteMoeForCausalLM
from coreai_models.primitives.macos.cache import KVCache


def _make_granite_moe_config() -> GraniteMoeConfig:
    # Granite's multipliers differ from 1.0 so the test covers each of them.
    return GraniteMoeConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=32,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=100,
        max_position_embeddings=32,
        rope_theta=10000.0,
        embedding_multiplier=12.0,
        attention_multiplier=0.125,
        residual_multiplier=0.22,
        logits_scaling=6.0,
        tie_word_embeddings=True,
    )


def _models(config: GraniteMoeConfig) -> tuple[torch.nn.Module, torch.nn.Module]:
    torch.manual_seed(0)
    hf_model = HFGraniteMoeForCausalLM(config).to(torch.float32).eval()
    our_model = GraniteMoeForCausalLM(config, model_device="cpu").to(torch.float32).eval()
    sd = dict(hf_model.state_dict())
    our_model._mutate_state_dict(sd)
    our_model.load_state_dict(sd, assign=True, strict=True)
    return hf_model, our_model


class TestmacOSGraniteMoeForCausalLM:
    """Test macOS GraniteMoeForCausalLM against HuggingFace reference."""

    def test_forward_parity_single_token(self):
        config = _make_granite_moe_config()
        hf_model, our_model = _models(config)
        input_ids = torch.randint(0, 100, (1, 1))
        position_ids = torch.tensor([[0]], dtype=torch.int32)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)
        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(input_ids=input_ids, position_ids=position_ids.long())
        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-5, rtol=1e-5)

    def test_forward_parity_multi_token(self):
        seq_len = 8
        config = _make_granite_moe_config()
        hf_model, our_model = _models(config)
        input_ids = torch.randint(0, 100, (1, seq_len))
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)
        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(input_ids=input_ids, position_ids=position_ids.long())
        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-5, rtol=1e-5)

    def test_mutate_state_dict_splits_input_linear(self):
        config = _make_granite_moe_config()
        hf_model = HFGraniteMoeForCausalLM(config)
        our_model = GraniteMoeForCausalLM(config, model_device="cpu")
        sd = dict(hf_model.state_dict())
        gate_up = sd["model.layers.0.block_sparse_moe.input_linear.weight"].clone()
        down = sd["model.layers.0.block_sparse_moe.output_linear.weight"].clone()
        router = sd["model.layers.0.block_sparse_moe.router.layer.weight"].clone()
        our_model._mutate_state_dict(sd)
        prefix = "model.layers.0.block_sparse_moe"
        units = config.intermediate_size
        assert f"{prefix}.input_linear.weight" not in sd
        torch.testing.assert_close(
            sd[f"{prefix}.switch_mlp.gate_proj.weight"][0], gate_up[:, :units]
        )
        torch.testing.assert_close(sd[f"{prefix}.switch_mlp.up_proj.weight"][0], gate_up[:, units:])
        torch.testing.assert_close(sd[f"{prefix}.switch_mlp.down_proj.weight"][0], down)
        torch.testing.assert_close(sd[f"{prefix}.gate.weight"], router)
        assert "model.layers.0.self_attn.qkv_proj.weight" in sd
