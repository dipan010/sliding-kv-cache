"""Correctness tests for RingBufferKVCache."""

from __future__ import annotations

import torch

from sliding_kv_cache.ring_buffer import RingBufferKVCache

# Test dimensions
B, H, D = 1, 2, 8  # batch, kv_heads, head_dim
N_LAYERS = 2


def _make_kv(seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Create K,V tensors with values encoding their absolute position.

    Each token at position p has all elements set to float(p),
    making it trivial to verify which tokens are in the cache.
    """
    k = torch.zeros(B, H, seq_len, D)
    v = torch.zeros(B, H, seq_len, D)
    for i in range(seq_len):
        k[:, :, i, :] = float(offset + i)
        v[:, :, i, :] = float(offset + i)
    return k, v


class TestRingBufferBasics:
    def test_single_token_insert(self) -> None:
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=4)
        k, v = _make_kv(1, offset=0)
        k_out, v_out = cache.update_and_fetch(0, 0, k, v)

        assert k_out.shape == (B, H, 1, D)
        assert cache.get_seq_len() == 1
        torch.testing.assert_close(k_out[0, 0, 0, 0], torch.tensor(0.0))

    def test_fill_without_overflow(self) -> None:
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(W):
            k, v = _make_kv(1, offset=pos)
            k_out, v_out = cache.update_and_fetch(0, pos, k, v)

        assert cache.get_seq_len() == W
        assert k_out.shape == (B, H, W, D)
        # Verify all positions present in order
        for i in range(W):
            torch.testing.assert_close(k_out[0, 0, i, 0], torch.tensor(float(i)))

    def test_position_ids_before_overflow(self) -> None:
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)
        for pos in range(W):
            k, v = _make_kv(1, offset=pos)
            cache.update_and_fetch(0, pos, k, v)

        positions = cache.get_position_ids()
        expected = torch.arange(W)
        torch.testing.assert_close(positions, expected)


class TestRingBufferEviction:
    def test_3w_tokens_returns_last_w(self) -> None:
        """THE KEY TEST: feed 3W tokens, verify cache holds exactly the last W."""
        W = 8
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        total = 3 * W  # 24 tokens
        for pos in range(total):
            k, v = _make_kv(1, offset=pos)
            k_out, v_out = cache.update_and_fetch(0, pos, k, v)

        assert cache.get_seq_len() == W
        assert k_out.shape == (B, H, W, D)

        # Cache should contain positions [total-W ... total-1] = [16..23]
        for i in range(W):
            expected_pos = total - W + i
            torch.testing.assert_close(
                k_out[0, 0, i, 0], torch.tensor(float(expected_pos))
            )

    def test_positions_after_eviction(self) -> None:
        """Position IDs must reflect the surviving tokens' absolute positions."""
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(10):
            k, v = _make_kv(1, offset=pos)
            cache.update_and_fetch(0, pos, k, v)

        positions = cache.get_position_ids()
        expected = torch.tensor([6, 7, 8, 9])
        torch.testing.assert_close(positions, expected)

    def test_eviction_preserves_order(self) -> None:
        """After wraparound, fetched K,V must be in position-ascending order."""
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        # Fill 6 tokens into window of 4 — write pointer wraps
        for pos in range(6):
            k, v = _make_kv(1, offset=pos)
            k_out, _ = cache.update_and_fetch(0, pos, k, v)

        # Should be [2, 3, 4, 5] in order
        for i, expected_pos in enumerate([2, 3, 4, 5]):
            torch.testing.assert_close(
                k_out[0, 0, i, 0], torch.tensor(float(expected_pos))
            )

    def test_multi_layer_consistency(self) -> None:
        """All layers should return the same position ordering."""
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(6):
            k, v = _make_kv(1, offset=pos)
            k0, _ = cache.update_and_fetch(0, pos, k, v)
            k1, _ = cache.update_and_fetch(1, pos, k, v)

        # Both layers should have the same values in the same order
        torch.testing.assert_close(k0, k1)


class TestRingBufferBatchInsert:
    def test_prefill_within_window(self) -> None:
        """Batch insert (prefill) that fits within the window."""
        W = 8
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)
        k, v = _make_kv(5, offset=0)
        k_out, _ = cache.update_and_fetch(0, 0, k, v)

        assert cache.get_seq_len() == 5
        for i in range(5):
            torch.testing.assert_close(k_out[0, 0, i, 0], torch.tensor(float(i)))

    def test_prefill_exceeding_window(self) -> None:
        """Batch insert larger than window keeps only last W tokens."""
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)
        k, v = _make_kv(10, offset=0)
        k_out, _ = cache.update_and_fetch(0, 0, k, v)

        assert cache.get_seq_len() == W
        # Should have positions [6, 7, 8, 9]
        for i in range(W):
            torch.testing.assert_close(
                k_out[0, 0, i, 0], torch.tensor(float(6 + i))
            )

    def test_prefill_then_generate(self) -> None:
        """Prefill with 6 tokens into W=4, then generate 3 more."""
        W = 4
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=W)

        # Prefill
        k, v = _make_kv(6, offset=0)
        cache.update_and_fetch(0, 0, k, v)

        # Generate 3 tokens one at a time
        for pos in range(6, 9):
            k, v = _make_kv(1, offset=pos)
            k_out, _ = cache.update_and_fetch(0, pos, k, v)

        # Should have [5, 6, 7, 8]
        positions = cache.get_position_ids()
        expected = torch.tensor([5, 6, 7, 8])
        torch.testing.assert_close(positions, expected)


class TestRingBufferReset:
    def test_reset_clears_state(self) -> None:
        cache = RingBufferKVCache(N_LAYERS, H, D, max_window=4)
        k, v = _make_kv(3, offset=0)
        cache.update_and_fetch(0, 0, k, v)

        cache.reset()
        assert cache.get_seq_len() == 0
        assert len(cache.get_position_ids()) == 0
