"""Contiguous sliding-window KV cache for ANE inference.

Maintains a strictly contiguous memory layout by shifting (compacting)
data when the window overflows. This is required by Apple's Neural
Engine (ANE), which cannot perform strided/gathered reads efficiently.

The tradeoff: O(W) compaction cost on eviction vs O(1) ring-buffer
updates on GPU. ANE's lack of scatter/gather hardware makes this
the only viable approach for on-device sliding-window attention.
"""

from __future__ import annotations

import torch

from sliding_kv_cache.interface import KVCache


class ContiguousSlidingKVCache(KVCache):
    """Fixed-window KV cache with contiguous compaction.

    K,V are stored in position order at all times. When insertion
    would exceed the window, the oldest entries are evicted and
    remaining data is shifted left to maintain contiguity.

    This shift is an O(W) memcpy per eviction event — the cost of
    ANE compatibility. In practice, eviction happens once per token
    during generation after the window fills, so the amortized cost
    per token is O(W).
    """

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_window: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self._window_size = max_window
        self.n_layers = n_layers

        self.k_buf = torch.zeros(
            n_layers, batch_size, n_kv_heads, max_window, head_dim, dtype=dtype
        )
        self.v_buf = torch.zeros(
            n_layers, batch_size, n_kv_heads, max_window, head_dim, dtype=dtype
        )

        self._positions = torch.full((max_window,), -1, dtype=torch.long)
        self._num_valid = 0

    @property
    def window_size(self) -> int:
        return self._window_size

    def get_seq_len(self) -> int:
        return self._num_valid

    def get_position_ids(self) -> torch.Tensor:
        if self._num_valid == 0:
            return torch.zeros(0, dtype=torch.long)
        return self._positions[: self._num_valid].clone()

    def reset(self) -> None:
        self.k_buf.zero_()
        self.v_buf.zero_()
        self._positions.fill_(-1)
        self._num_valid = 0

    def _compact(self, keep: int) -> None:
        """Shift the last `keep` entries to the front of the buffer.

        This is the O(W) compaction step required for contiguous memory.
        All layers are compacted together to keep positions consistent.
        """
        if keep <= 0:
            self._num_valid = 0
            return

        start = self._num_valid - keep
        # Clone is critical — source and destination overlap in the buffer.
        self.k_buf[:, :, :, :keep, :] = self.k_buf[:, :, :, start : self._num_valid, :].clone()
        self.v_buf[:, :, :, :keep, :] = self.v_buf[:, :, :, start : self._num_valid, :].clone()
        self._positions[:keep] = self._positions[start : self._num_valid].clone()
        self._num_valid = keep

    def update_and_fetch(
        self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_len = k.shape[2]

        if query_len > self._window_size:
            # More tokens than window: only keep the last window_size
            trim = query_len - self._window_size
            k = k[:, :, trim:, :]
            v = v[:, :, trim:, :]
            offset = offset + trim
            query_len = self._window_size

        total_needed = self._num_valid + query_len
        if total_needed > self._window_size:
            # Evict oldest to make room. Compaction runs on the first
            # layer call; subsequent layers find the buffer already
            # compacted (positions are shared).
            keep = self._window_size - query_len
            if layer_idx == 0:
                self._compact(keep)

        # Layer 0 updates _num_valid; subsequent layers write to the
        # same slots layer 0 wrote to (= _num_valid - query_len).
        write_start = self._num_valid if layer_idx == 0 else self._num_valid - query_len

        self.k_buf[layer_idx, :, :, write_start : write_start + query_len, :] = k
        self.v_buf[layer_idx, :, :, write_start : write_start + query_len, :] = v

        if layer_idx == 0:
            for i in range(query_len):
                self._positions[write_start + i] = offset + i
            self._num_valid = write_start + query_len

        valid = self._num_valid
        return (
            self.k_buf[layer_idx, :, :, :valid, :],
            self.v_buf[layer_idx, :, :, :valid, :],
        )
