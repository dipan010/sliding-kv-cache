#!/usr/bin/env python3
"""Benchmark: RingBufferKVCache vs ContiguousSlidingKVCache update cost.

Measures per-token update latency for both cache implementations across
different window sizes. The ring buffer has O(1) write + O(W log W) fetch
(due to position-sorted gather). The contiguous cache has O(W) compaction
on every eviction.

Usage:
    uv run python benchmarks/benchmark.py
"""

from __future__ import annotations

import time

import torch

from sliding_kv_cache.contiguous import ContiguousSlidingKVCache
from sliding_kv_cache.ring_buffer import RingBufferKVCache


def benchmark_cache(
    cache_cls: type,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    window_size: int,
    n_tokens: int,
    batch_size: int = 1,
) -> dict[str, float]:
    """Benchmark a cache implementation.

    Returns dict with:
        - prefill_ms: time for initial window fill
        - generation_us: mean per-token time during generation (post-fill)
        - generation_p99_us: 99th percentile per-token time
    """
    cache = cache_cls(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_window=window_size,
        batch_size=batch_size,
    )

    # Prefill
    k_prefill = torch.randn(batch_size, n_kv_heads, window_size, head_dim)
    v_prefill = torch.randn(batch_size, n_kv_heads, window_size, head_dim)

    t0 = time.perf_counter()
    for layer in range(n_layers):
        cache.update_and_fetch(layer, 0, k_prefill, v_prefill)
    prefill_ms = (time.perf_counter() - t0) * 1000

    # Generation: one token at a time, measuring each update
    gen_times: list[float] = []
    for tok in range(window_size, window_size + n_tokens):
        k = torch.randn(batch_size, n_kv_heads, 1, head_dim)
        v = torch.randn(batch_size, n_kv_heads, 1, head_dim)

        t0 = time.perf_counter()
        for layer in range(n_layers):
            cache.update_and_fetch(layer, tok, k, v)
        gen_times.append((time.perf_counter() - t0) * 1e6)

    gen_times.sort()
    mean_us = sum(gen_times) / len(gen_times)
    p99_idx = int(len(gen_times) * 0.99)
    p99_us = gen_times[p99_idx] if p99_idx < len(gen_times) else gen_times[-1]

    return {
        "prefill_ms": round(prefill_ms, 2),
        "generation_us": round(mean_us, 1),
        "generation_p99_us": round(p99_us, 1),
    }


def main() -> None:
    print("=" * 70)
    print("Benchmark: RingBufferKVCache vs ContiguousSlidingKVCache")
    print("=" * 70)

    configs = [
        {"window_size": 128, "n_layers": 4, "n_kv_heads": 4, "head_dim": 64},
        {"window_size": 512, "n_layers": 4, "n_kv_heads": 4, "head_dim": 64},
        {"window_size": 2048, "n_layers": 4, "n_kv_heads": 4, "head_dim": 64},
    ]

    n_gen_tokens = 200

    for cfg in configs:
        W = cfg["window_size"]
        print(f"\n--- Window={W}, layers={cfg['n_layers']}, "
              f"kv_heads={cfg['n_kv_heads']}, head_dim={cfg['head_dim']} ---")

        ring_stats = benchmark_cache(
            RingBufferKVCache, n_tokens=n_gen_tokens, **cfg  # type: ignore[arg-type]
        )
        contig_stats = benchmark_cache(
            ContiguousSlidingKVCache, n_tokens=n_gen_tokens, **cfg  # type: ignore[arg-type]
        )

        print(f"  {'Metric':<25} {'Ring Buffer':>15} {'Contiguous':>15} {'Ratio':>10}")
        print(f"  {'─' * 25} {'─' * 15} {'─' * 15} {'─' * 10}")
        print(f"  {'Prefill (ms)':<25} {ring_stats['prefill_ms']:>15.2f} "
              f"{contig_stats['prefill_ms']:>15.2f} "
              f"{ring_stats['prefill_ms'] / max(contig_stats['prefill_ms'], 0.01):>9.1f}x")
        print(f"  {'Generation mean (μs)':<25} {ring_stats['generation_us']:>15.1f} "
              f"{contig_stats['generation_us']:>15.1f} "
              f"{ring_stats['generation_us'] / max(contig_stats['generation_us'], 0.01):>9.1f}x")
        p99_ratio = ring_stats["generation_p99_us"] / max(
            contig_stats["generation_p99_us"], 0.01
        )
        print(f"  {'Generation p99 (μs)':<25} {ring_stats['generation_p99_us']:>15.1f} "
              f"{contig_stats['generation_p99_us']:>15.1f} "
              f"{p99_ratio:>9.1f}x")

    print("\n" + "=" * 70)
    print("Analysis:")
    print("  Ring buffer: O(1) write + O(W log W) gather for sorted fetch.")
    print("  Contiguous:  O(W) memcpy compaction on every eviction.")
    print("  At large W, contiguous compaction dominates; ring buffer wins.")
    print("  On ANE hardware, contiguous is mandatory (no scatter/gather).")
    print("=" * 70)


if __name__ == "__main__":
    main()
