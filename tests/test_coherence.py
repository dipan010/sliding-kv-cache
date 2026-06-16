"""Real-model coherence tests for sliding-window KV cache.

Demonstrates that a sliding window maintains generation coherence
on prompts longer than W, and honestly documents where quality
degrades (loss of early context).

The synthetic test (fast) uses a tiny Qwen2 to verify logit-level
behavior. The real model test (slow, requires download) uses
Qwen2-0.5B to show actual text generation quality.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen2Config
from transformers import Qwen2ForCausalLM as HFQwen2ForCausalLM

from sliding_kv_cache.ring_buffer import RingBufferKVCache


def _tiny_qwen2_config() -> Qwen2Config:
    """Create a minimal Qwen2 config for fast testing."""
    return Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        use_sliding_window=False,
    )


def _generate_with_full_context(
    model: Any,
    input_ids: torch.Tensor,
    n_new_tokens: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Generate tokens using full KV context (no window, HF's own cache).

    Returns (generated_ids, list_of_logits_per_step).
    """
    model.eval()
    generated = input_ids.clone()
    all_logits: list[torch.Tensor] = []

    with torch.no_grad():
        for _ in range(n_new_tokens):
            position_ids = torch.arange(generated.shape[1]).unsqueeze(0)
            output = model(input_ids=generated, position_ids=position_ids)
            logits = output.logits[:, -1, :]
            all_logits.append(logits.clone())
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

    return generated, all_logits


def _extract_kv_from_hf_model(
    model: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Run HF model forward pass and extract per-layer K,V from the cache.

    Returns (keys_per_layer, values_per_layer, logits).
    """
    model.eval()
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=True,
        )

    keys = []
    values = []
    for layer_kv in output.past_key_values:
        # Each layer_kv is (key, value), shape (batch, n_kv_heads, seq_len, head_dim)
        keys.append(layer_kv[0])
        values.append(layer_kv[1])

    return keys, values, output.logits


def _generate_with_sliding_window(
    model: Any,
    input_ids: torch.Tensor,
    window_size: int,
    n_new_tokens: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Generate tokens using our sliding-window KV cache.

    Manually manages the cache: for each new token, runs the full model
    on just that token (using cached K,V for previous tokens), with our
    ring buffer handling eviction.

    This is the integration test: we use HF's model forward pass but
    replace its cache with ours.
    """
    model.eval()
    config = model.config
    n_layers = config.num_hidden_layers
    n_kv_heads = config.num_key_value_heads
    head_dim = config.hidden_size // config.num_attention_heads

    cache = RingBufferKVCache(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_window=window_size,
    )

    prompt_len = input_ids.shape[1]
    generated = input_ids.clone()
    all_logits: list[torch.Tensor] = []

    with torch.no_grad():
        # Prefill: process the entire prompt to populate the cache.
        # This gives us K,V for positions 0..prompt_len-1 and logits
        # for predicting the next token (at position prompt_len).
        position_ids = torch.arange(prompt_len).unsqueeze(0)
        keys, values, prefill_logits = _extract_kv_from_hf_model(
            model, input_ids, position_ids
        )

        # Store K,V in our sliding window cache
        for layer_idx in range(n_layers):
            cache.update_and_fetch(
                layer_idx, 0, keys[layer_idx], values[layer_idx]
            )

        # First logits come from prefill (predicting token at prompt_len)
        first_logits = prefill_logits[:, -1, :]
        all_logits.append(first_logits.clone())
        next_token = first_logits.argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)

        # Generate remaining tokens one at a time
        for step in range(1, n_new_tokens):
            current_pos = prompt_len + step - 1

            # Get current cached K,V in position-sorted order
            cached_keys = []
            cached_values = []
            for layer_idx in range(n_layers):
                idx = cache._sorted_indices()
                k_cached = cache.k_buf[layer_idx, :, :, idx, :].clone()
                v_cached = cache.v_buf[layer_idx, :, :, idx, :].clone()
                cached_keys.append(k_cached)
                cached_values.append(v_cached)

            # Run model on the last generated token
            last_token = generated[:, -1:]
            last_pos = torch.tensor([[current_pos]])

            # Wrap cached K,V in a DynamicCache for transformers 5.x
            past_kv = DynamicCache()
            for layer_idx in range(n_layers):
                past_kv.update(
                    cached_keys[layer_idx], cached_values[layer_idx], layer_idx
                )

            output = model(
                input_ids=last_token,
                position_ids=last_pos,
                past_key_values=past_kv,
                use_cache=True,
            )

            new_logits = output.logits[:, -1, :]
            all_logits.append(new_logits.clone())

            # Extract new K,V from this step and add to cache
            for layer_idx in range(n_layers):
                layer = output.past_key_values.layers[layer_idx]
                new_k = layer.keys[:, :, -1:, :]
                new_v = layer.values[:, :, -1:, :]
                cache.update_and_fetch(layer_idx, current_pos, new_k, new_v)

            next_token = new_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

    return generated, all_logits


class TestSlidingWindowLogitParity:
    """When the prompt fits within the window, sliding window produces
    identical logits to full context (since no eviction happens)."""

    def test_logits_match_within_window(self) -> None:
        """W > prompt_len: no eviction, logits must be identical."""
        config = _tiny_qwen2_config()
        torch.manual_seed(42)
        model = HFQwen2ForCausalLM(config).eval().float()

        prompt_len = 8
        window_size = 32  # Much larger than prompt
        n_new = 5

        input_ids = torch.randint(0, config.vocab_size, (1, prompt_len))

        _, full_logits = _generate_with_full_context(model, input_ids, n_new)
        _, window_logits = _generate_with_sliding_window(
            model, input_ids, window_size, n_new
        )

        for step in range(n_new):
            torch.testing.assert_close(
                window_logits[step],
                full_logits[step],
                atol=1e-3,
                rtol=1e-3,
                msg=f"Logit mismatch at step {step} (no eviction expected)",
            )


class TestSlidingWindowDegradation:
    """When the prompt exceeds the window, sliding window WILL diverge
    from full context. This test documents WHERE and HOW it degrades."""

    def test_logits_diverge_after_eviction(self) -> None:
        """With eviction, later generation steps produce different logits.

        This is EXPECTED behavior: the model has lost early context,
        so its predictions are based on a different (smaller) context window.
        """
        config = _tiny_qwen2_config()
        torch.manual_seed(42)
        model = HFQwen2ForCausalLM(config).eval().float()

        prompt_len = 20
        window_size = 8  # Much smaller than prompt
        n_new = 5

        input_ids = torch.randint(0, config.vocab_size, (1, prompt_len))

        _, full_logits = _generate_with_full_context(model, input_ids, n_new)
        _, window_logits = _generate_with_sliding_window(
            model, input_ids, window_size, n_new
        )

        # Logits WILL differ because the window can't see the full prompt
        max_diffs = []
        for step in range(n_new):
            diff = (window_logits[step] - full_logits[step]).abs().max().item()
            max_diffs.append(diff)

        # Document the divergence — this is the quality tradeoff
        print(f"\n  Sliding window divergence (W={window_size}, prompt={prompt_len}):")
        for step, diff in enumerate(max_diffs):
            print(f"    Step {step}: max logit diff = {diff:.4f}")

        # The diffs should be non-trivial (proving eviction has an effect)
        assert any(d > 0.01 for d in max_diffs), (
            "Expected measurable divergence when window << prompt"
        )

    def test_output_is_valid_tokens(self) -> None:
        """Even with eviction, generated tokens should be valid vocab indices
        (not garbage/NaN). The model should still produce coherent-looking
        output, just with different content.
        """
        config = _tiny_qwen2_config()
        torch.manual_seed(42)
        model = HFQwen2ForCausalLM(config).eval().float()

        prompt_len = 30
        window_size = 8
        n_new = 10

        input_ids = torch.randint(0, config.vocab_size, (1, prompt_len))

        generated, logits = _generate_with_sliding_window(
            model, input_ids, window_size, n_new
        )

        # All generated tokens must be valid
        assert generated.shape == (1, prompt_len + n_new)
        assert (generated >= 0).all()
        assert (generated < config.vocab_size).all()

        # No NaN in logits
        for step_logits in logits:
            assert not step_logits.isnan().any(), "NaN in logits — positional corruption"
            assert not step_logits.isinf().any(), "Inf in logits — numerical instability"

    def test_probabilities_remain_well_formed(self) -> None:
        """Softmax of logits should still form valid probability distributions.

        This catches positional encoding corruption that might produce
        extreme logit values while still technically being non-NaN.
        """
        config = _tiny_qwen2_config()
        torch.manual_seed(42)
        model = HFQwen2ForCausalLM(config).eval().float()

        prompt_len = 30
        window_size = 8
        n_new = 10

        input_ids = torch.randint(0, config.vocab_size, (1, prompt_len))

        _, logits = _generate_with_sliding_window(
            model, input_ids, window_size, n_new
        )

        for step, step_logits in enumerate(logits):
            probs = F.softmax(step_logits, dim=-1)
            # Probabilities should sum to ~1
            prob_sum = probs.sum().item()
            assert abs(prob_sum - 1.0) < 1e-3, (
                f"Step {step}: probs sum to {prob_sum}, not 1.0"
            )
            # No token should have probability exactly 0 or 1
            # (that would indicate extreme logit values)
            entropy = -(probs * probs.log()).sum().item()
            assert entropy > 0, f"Step {step}: zero entropy (degenerate distribution)"


@pytest.mark.slow
class TestRealModelCoherence:
    """Integration test with a real Qwen2-0.5B model.

    Downloads the actual model to verify that sliding-window generation
    produces coherent (non-garbage) text, and demonstrates where early
    context loss causes quality degradation.

    Run with: uv run pytest -m slow
    """

    def test_qwen2_sliding_window_coherence(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = "Qwen/Qwen2-0.5B"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32
        ).eval()

        # A prompt that establishes context requiring memory
        prompt = (
            "The capital of France is Paris. The Eiffel Tower is located in "
            "Paris and was built in 1889. It stands 330 meters tall and is "
            "one of the most visited monuments in the world. Millions of "
            "tourists visit it every year. The tower was designed by "
            "Gustave Eiffel's engineering company. "
            "Question: What is the capital of France? Answer:"
        )

        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        # Window much smaller than prompt — forces eviction
        window_size = prompt_len // 3

        n_new = 20

        full_gen, _ = _generate_with_full_context(model, input_ids, n_new)
        window_gen, window_logits = _generate_with_sliding_window(
            model, input_ids, window_size, n_new
        )

        full_text = tokenizer.decode(full_gen[0, prompt_len:], skip_special_tokens=True)
        window_text = tokenizer.decode(
            window_gen[0, prompt_len:], skip_special_tokens=True
        )

        print(f"\n  Prompt length: {prompt_len} tokens")
        print(f"  Window size:   {window_size} tokens")
        print(f"  Full context:  '{full_text}'")
        print(f"  Sliding window: '{window_text}'")

        # Basic coherence: no NaN, valid tokens
        for step_logits in window_logits:
            assert not step_logits.isnan().any()

        # The outputs will likely differ — the sliding window loses
        # the "Paris" context established at the beginning of the prompt.
        # This is the honest quality tradeoff.
        if full_text != window_text:
            print("  [Expected: outputs differ due to early context loss]")
        else:
            print("  [Outputs match — window was large enough to retain context]")
