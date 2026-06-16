"""Abstract KV cache interface matching apple/coreai-models' contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class KVCache(ABC):
    """Abstract base class for KV caches.

    Mirrors the contract from apple/coreai-models:
        update_and_fetch(layer_idx, offset, k, v) -> (k_cache, v_cache)

    Tensor layout: (batch, n_kv_heads, seq_len, head_dim)
    - This is the macOS/GPU layout from coreai-models
    - seq_len is dimension 2 (after batch and heads)

    The `offset` parameter is the absolute position in the full sequence
    where the new tokens start. For generation:
        offset = total_tokens_seen - query_len

    Sliding-window implementations evict tokens beyond the window,
    but must preserve positional correctness for RoPE-based models.
    """

    @abstractmethod
    def update_and_fetch(
        self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Insert new K,V at offset, return cached K,V for attention.

        Args:
            layer_idx: Transformer layer index.
            offset: Absolute position of the first new token.
            k: New key tensor, shape (batch, n_kv_heads, query_len, head_dim).
            v: New value tensor, same shape as k.

        Returns:
            (k_cache, v_cache): Cached tensors for attention computation.
            Shape: (batch, n_kv_heads, valid_len, head_dim) where
            valid_len <= window_size.
        """
        ...

    @abstractmethod
    def get_position_ids(self) -> torch.Tensor:
        """Return absolute position IDs for all valid cache entries.

        Shape: (valid_len,), dtype long. Entries are in the same order
        as the K,V returned by update_and_fetch.
        """
        ...

    @abstractmethod
    def get_seq_len(self) -> int:
        """Return number of valid entries currently in the cache."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear all cached entries."""
        ...

    @property
    @abstractmethod
    def window_size(self) -> int:
        """Maximum number of tokens the cache can hold."""
        ...
