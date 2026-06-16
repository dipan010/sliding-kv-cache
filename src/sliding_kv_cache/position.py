"""Position remapping strategies for sliding-window KV caches.

The core problem: a model trained with absolute position encodings (RoPE)
has K,V values in the cache with rotations baked in at their original
absolute positions. When the sliding window evicts old tokens, the
remaining cached entries still carry their original rotations.

Key insight: RoPE is a RELATIVE position encoding. The attention score
between query at position q and key at position k depends only on
the rotation angle theta * (q - k), i.e., the position DIFFERENCE.
This means:

1. Cached K values with their baked-in rotations are already correct
   for computing attention — no un-rotation/re-rotation needed.
2. The query's position_id must continue using absolute positions
   so the relative differences are preserved.
3. Position remapping is only needed when absolute positions exceed
   the model's max_position_embeddings (extrapolation territory).

This module provides:
- `absolute_positions()`: the default — just use absolute positions
- `contiguous_remap()`: shift positions to [0..W-1] for models with
  short max_position_embeddings (StreamingLLM-style)
- `sink_aware_remap()`: keep first S "sink" positions fixed,
  remap the rest contiguously (StreamingLLM with attention sinks)
"""

from __future__ import annotations

import torch

from sliding_kv_cache.interface import KVCache


def absolute_positions(cache: KVCache, new_offset: int) -> torch.Tensor:
    """Return position_ids using absolute positions (default for RoPE).

    For RoPE models within their trained context length, this is the
    correct and simplest approach. The cached K values already have
    rotations for their original positions baked in, and the relative
    position differences are automatically correct.

    Args:
        cache: The KV cache with tracked positions.
        new_offset: Absolute position of the new query token.

    Returns:
        position_ids tensor of shape (1, cache_len + 1) for attention.
    """
    cached_positions = cache.get_position_ids()
    all_positions = torch.cat([cached_positions, torch.tensor([new_offset])])
    return all_positions.unsqueeze(0)


def contiguous_remap(cache: KVCache, new_offset: int) -> torch.Tensor:
    """Remap positions to a contiguous range [0..W].

    Use this when absolute positions would exceed max_position_embeddings.
    The remapping preserves relative ordering but shifts everything down
    so the oldest cached token is at position 0.

    IMPORTANT: This changes the relative position distances. If the
    original positions were [1000, 1001, 1002, 1003] and the new token
    is at 1004, contiguous remapping gives [0, 1, 2, 3, 4]. The relative
    distances are preserved (each adjacent pair differs by 1), which is
    correct for recent tokens in a sliding window.

    However, this approach CANNOT be used with pre-rotated K values in
    the cache. It requires either:
    (a) Storing un-rotated K and applying RoPE during attention, or
    (b) Accepting that cached rotations are "wrong" and relying on the
        model's robustness (works surprisingly well in practice for
        models trained with large context windows).

    Args:
        cache: The KV cache with tracked positions.
        new_offset: Absolute position of the new query token (ignored
            for remapping; only ordering matters).

    Returns:
        Contiguous position_ids (1, cache_len + 1).
    """
    seq_len = cache.get_seq_len() + 1
    return torch.arange(seq_len).unsqueeze(0)


def sink_aware_remap(
    cache: KVCache,
    new_offset: int,
    n_sink_tokens: int = 4,
) -> torch.Tensor:
    """StreamingLLM-style remapping: keep sink positions, shift the rest.

    The StreamingLLM paper (Xiao et al., 2023) found that the first few
    tokens in a sequence act as "attention sinks" — they accumulate
    disproportionate attention mass regardless of content. Evicting them
    causes catastrophic quality degradation.

    This remapping strategy:
    1. Preserves sink tokens at their original positions [0..S-1]
    2. Maps the remaining cached tokens to [S..S+remaining-1]
    3. The new token gets position S+remaining

    This keeps sink positions valid (their cached rotations match)
    and makes recent token positions contiguous starting from S.

    NOTE: This is a position remapping for the QUERY side. The cached
    K values still have their original rotations. For this to work
    correctly with pre-rotated K, the cache must actually hold the
    sink tokens at their original positions (not evict them).

    Args:
        cache: KV cache (must retain sink tokens).
        new_offset: Absolute position of new token.
        n_sink_tokens: Number of initial tokens to preserve as sinks.

    Returns:
        Remapped position_ids (1, cache_len + 1).
    """
    cached_positions = cache.get_position_ids()
    total_cached = len(cached_positions)
    total_len = total_cached + 1

    remapped = torch.zeros(total_len, dtype=torch.long)

    if total_cached <= n_sink_tokens:
        # Haven't filled past sinks yet — just use absolute positions
        remapped[:total_cached] = cached_positions
        remapped[total_cached] = new_offset
    else:
        # Sink tokens keep their original positions
        remapped[:n_sink_tokens] = cached_positions[:n_sink_tokens]
        # Remaining tokens get contiguous positions starting from n_sink_tokens
        n_recent = total_cached - n_sink_tokens
        remapped[n_sink_tokens : n_sink_tokens + n_recent] = torch.arange(
            n_sink_tokens, n_sink_tokens + n_recent
        )
        # New token follows
        remapped[total_cached] = n_sink_tokens + n_recent

    return remapped.unsqueeze(0)
