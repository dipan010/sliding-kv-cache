"""Ring-buffer KV cache for GPU inference.

O(1) updates via modular write pointer. Fetched K,V are non-contiguous
(gathered via index reordering), which is fine on GPUs where strided
access is fast. This is the standard approach for sliding-window
attention on CUDA.
"""

from __future__ import annotations

import torch

from sliding_kv_cache.interface import KVCache


class RingBufferKVCache(KVCache):
    """Fixed-window KV cache using a circular buffer.

    Internally, K and V are stored in a fixed-size buffer of shape
    (n_layers, batch, n_kv_heads, window_size, head_dim). A write
    pointer wraps around modulo window_size, overwriting the oldest
    entries when the buffer is full.

    On fetch, entries are gathered in position-sorted order so the
    returned tensors have the correct temporal ordering for attention.
    This gather produces a non-contiguous view — acceptable on GPUs
    but not on ANE (see ContiguousSlidingKVCache).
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

        # Absolute position stored in each slot (-1 = empty)
        self._slot_positions = torch.full((max_window,), -1, dtype=torch.long)
        self._write_ptr = 0
        self._step_write_ptr = 0
        self._num_valid = 0

    @property
    def window_size(self) -> int:
        return self._window_size

    def get_seq_len(self) -> int:
        return self._num_valid

    def get_position_ids(self) -> torch.Tensor:
        if self._num_valid == 0:
            return torch.zeros(0, dtype=torch.long)
        positions = self._slot_positions[: self._window_size].clone()
        valid_mask = positions >= 0
        valid_positions = positions[valid_mask]
        sorted_positions, _ = valid_positions.sort()
        return sorted_positions

    def reset(self) -> None:
        self.k_buf.zero_()
        self.v_buf.zero_()
        self._slot_positions.fill_(-1)
        self._write_ptr = 0
        self._step_write_ptr = 0
        self._num_valid = 0

    def _sorted_indices(self) -> torch.Tensor:
        """Return buffer indices sorted by their absolute position."""
        positions = self._slot_positions[: self._window_size].clone()
        valid_mask = positions >= 0
        # Set invalid slots to max so they sort last
        positions[~valid_mask] = positions.max() + 1 if valid_mask.any() else 0
        _, sort_idx = positions.sort()
        return sort_idx[: self._num_valid]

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

        # Snapshot the write pointer at the start of the step.
        # Layer 0 advances it; subsequent layers must use the same
        # starting position so all layers write to the same slots.
        if layer_idx == 0:
            self._step_write_ptr = self._write_ptr

        for i in range(query_len):
            slot = (self._step_write_ptr + i) % self._window_size
            self.k_buf[layer_idx, :, :, slot, :] = k[:, :, i, :]
            self.v_buf[layer_idx, :, :, slot, :] = v[:, :, i, :]
            if layer_idx == 0:
                self._slot_positions[slot] = offset + i

        if layer_idx == 0:
            self._write_ptr = (self._step_write_ptr + query_len) % self._window_size
            self._num_valid = min(self._num_valid + query_len, self._window_size)

        # Gather in position-sorted order for correct attention.
        idx = self._sorted_indices()
        k_out = self.k_buf[layer_idx, :, :, idx, :]
        v_out = self.v_buf[layer_idx, :, :, idx, :]
        return k_out, v_out
