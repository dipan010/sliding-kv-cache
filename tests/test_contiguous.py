"""Correctness tests for ContiguousSlidingKVCache."""

from __future__ import annotations

import torch

from sliding_kv_cache.contiguous import ContiguousSlidingKVCache

B, H, D = 1, 2, 8
N_LAYERS = 2


def _make_kv(seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """K,V with values encoding absolute position."""
    k = torch.zeros(B, H, seq_len, D)
    v = torch.zeros(B, H, seq_len, D)
    for i in range(seq_len):
        k[:, :, i, :] = float(offset + i)
        v[:, :, i, :] = float(offset + i)
    return k, v


class TestContiguousBasics:
    def test_single_token_insert(self) -> None:
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=4)
        k, v = _make_kv(1, offset=0)
        k_out, v_out = cache.update_and_fetch(0, 0, k, v)

        assert k_out.shape == (B, H, 1, D)
        assert cache.get_seq_len() == 1

    def test_fill_without_overflow(self) -> None:
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(W):
            k, v = _make_kv(1, offset=pos)
            k_out, _ = cache.update_and_fetch(0, pos, k, v)

        assert cache.get_seq_len() == W
        for i in range(W):
            torch.testing.assert_close(k_out[0, 0, i, 0], torch.tensor(float(i)))


class TestContiguousEviction:
    def test_3w_tokens_returns_last_w(self) -> None:
        """Feed 3W tokens, verify cache holds exactly the last W."""
        W = 8
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        total = 3 * W
        for pos in range(total):
            k, v = _make_kv(1, offset=pos)
            k_out, _ = cache.update_and_fetch(0, pos, k, v)

        assert cache.get_seq_len() == W
        for i in range(W):
            expected_pos = total - W + i
            torch.testing.assert_close(
                k_out[0, 0, i, 0], torch.tensor(float(expected_pos))
            )

    def test_positions_after_eviction(self) -> None:
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(10):
            k, v = _make_kv(1, offset=pos)
            cache.update_and_fetch(0, pos, k, v)

        positions = cache.get_position_ids()
        expected = torch.tensor([6, 7, 8, 9])
        torch.testing.assert_close(positions, expected)

    def test_contiguity_after_compaction(self) -> None:
        """After compaction, the K,V buffer is contiguous (no gather needed)."""
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(8):
            k, v = _make_kv(1, offset=pos)
            k_out, v_out = cache.update_and_fetch(0, pos, k, v)

        # The returned slice must be contiguous (ANE requirement)
        assert k_out.is_contiguous()
        assert v_out.is_contiguous()

    def test_multi_layer_consistency(self) -> None:
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(6):
            k, v = _make_kv(1, offset=pos)
            k0, _ = cache.update_and_fetch(0, pos, k, v)
            k1, _ = cache.update_and_fetch(1, pos, k, v)

        torch.testing.assert_close(k0, k1)


class TestContiguousBatchInsert:
    def test_prefill_within_window(self) -> None:
        W = 8
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)
        k, v = _make_kv(5, offset=0)
        k_out, _ = cache.update_and_fetch(0, 0, k, v)

        assert cache.get_seq_len() == 5
        for i in range(5):
            torch.testing.assert_close(k_out[0, 0, i, 0], torch.tensor(float(i)))

    def test_prefill_exceeding_window(self) -> None:
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)
        k, v = _make_kv(10, offset=0)
        k_out, _ = cache.update_and_fetch(0, 0, k, v)

        assert cache.get_seq_len() == W
        for i in range(W):
            torch.testing.assert_close(
                k_out[0, 0, i, 0], torch.tensor(float(6 + i))
            )

    def test_prefill_then_generate(self) -> None:
        W = 4
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        k, v = _make_kv(6, offset=0)
        cache.update_and_fetch(0, 0, k, v)

        for pos in range(6, 9):
            k, v = _make_kv(1, offset=pos)
            k_out, _ = cache.update_and_fetch(0, pos, k, v)

        positions = cache.get_position_ids()
        expected = torch.tensor([5, 6, 7, 8])
        torch.testing.assert_close(positions, expected)


class TestContiguousReset:
    def test_reset_clears_state(self) -> None:
        cache = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=4)
        k, v = _make_kv(3, offset=0)
        cache.update_and_fetch(0, 0, k, v)

        cache.reset()
        assert cache.get_seq_len() == 0
        assert len(cache.get_position_ids()) == 0


class TestContiguousMatchesRingBuffer:
    def test_both_caches_return_same_data(self) -> None:
        """Ring buffer and contiguous cache must return identical results."""
        from sliding_kv_cache.ring_buffer import RingBufferKVCache

        W = 6
        ring = RingBufferKVCache(N_LAYERS, H, D, max_window=W)
        contig = ContiguousSlidingKVCache(N_LAYERS, H, D, max_window=W)

        for pos in range(15):
            k, v = _make_kv(1, offset=pos)
            kr, vr = ring.update_and_fetch(0, pos, k, v)
            kc, vc = contig.update_and_fetch(0, pos, k, v)

        torch.testing.assert_close(kr, kc)
        torch.testing.assert_close(vr, vc)
        torch.testing.assert_close(ring.get_position_ids(), contig.get_position_ids())
