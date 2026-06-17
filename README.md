# sliding-kv-cache

Sliding-window KV cache implementations for long-context inference, solving the hardest correctness problem in bounded-memory generation: **evicting old tokens while keeping positional encoding valid**.

Inspired by apple/coreai-models' `KVCacheStrategy.chunked` (declared but [left unimplemented](https://github.com/apple/coreai-models)), this project provides two fully runnable, unit-tested cache variants modeling both real hardware constraints:

1. **RingBufferKVCache** (GPU variant) -- non-contiguous layouts are fine
2. **ContiguousSlidingKVCache** (ANE variant) -- contiguous memory required

## Architecture

### RingBufferKVCache (GPU)

```
Window size W = 6.  After inserting tokens A B C D E F G H:

Buffer slots:      [ G | H | C | D | E | F ]
                     ^           
                     write_ptr = 2

Slot positions:    [ 6 | 7 | 2 | 3 | 4 | 5 ]

Fetch (sorted):    [ C | D | E | F | G | H ]  (positions 2-7)
                     ^gather via index sort^

Update cost: O(1) write + O(W log W) sorted gather
Memory:      non-contiguous fetch (GPU scatter/gather is fast)
```

The ring buffer wraps around modulo W, overwriting the oldest slot. On fetch, entries are gathered in position-sorted order. This produces a non-contiguous view -- fine on GPUs where strided memory access has minimal overhead, but incompatible with ANE.

### ContiguousSlidingKVCache (ANE)

```
Window size W = 6.  After inserting tokens A B C D E F, then G:

Before compaction:  [ A | B | C | D | E | F ]  (full, need slot for G)
                                                
Compact (shift):    [ B | C | D | E | F | _ ]  (evict A, shift left)

After insert G:     [ B | C | D | E | F | G ]  (contiguous, positions 1-6)

Update cost: O(W) memcpy on every eviction
Memory:      always contiguous (ANE requirement)
```

**Why ANE can't use a ring buffer:** Apple's Neural Engine operates on fixed tensor layouts with no hardware support for scatter/gather indexing. The attention kernel receives K,V as a contiguous slab and reads it sequentially. A ring buffer's wrapped layout would require a gather operation that ANE cannot perform efficiently -- the gathered output would need to be materialized as a contiguous copy anyway, making the ring buffer pointless. Compaction pays the O(W) cost upfront to avoid this.

## Positional correctness after eviction

This is the part most people get wrong. The key insight:

**RoPE is a relative position encoding.** The attention score between query at position `p_q` and key at position `p_k` depends only on the rotation angle `theta * (p_q - p_k)` -- the position **difference**. Since K values in the cache already have RoPE rotations baked in at their original absolute positions, eviction doesn't invalidate them. The relative distances from the current query to surviving cached keys are automatically correct.

```
Full context (no eviction):
  Positions:  [ 0  1  2  3  4  5  6  7  8 ]
  Query at 8, key at 3:  relative = 5     <-- correct

After evicting 0-3 (window W=5):
  Positions:  [ 4  5  6  7  8 ]
  Query at 8, key at 4:  relative = 4     <-- still correct!
  (key at 4 still carries rotation for position 4)
```

### What doesn't work: naive position reset

A common mistake is resetting positions to `[0, 1, ..., W-1]` after eviction. This changes the relative distances between query and cached keys, corrupting attention patterns. The tests in `test_position.py` prove that absolute positions preserve correct relative distances.

### When position remapping IS needed

If absolute positions exceed the model's `max_position_embeddings` (extrapolation territory), you need to remap. The `position.py` module provides three strategies:

| Strategy | Description | Use case |
|----------|-------------|----------|
| `absolute_positions()` | Use original positions as-is | Default for RoPE within trained range |
| `contiguous_remap()` | Shift to `[0..W]` | When positions exceed max_position_embeddings |
| `sink_aware_remap()` | Keep first S sinks, shift rest | StreamingLLM-style long-context |

## Eviction / remap algorithm

```
On each generation step:

1. Model computes new K, V for the current token
   (RoPE rotation already applied at the token's absolute position)

2. Cache.update_and_fetch(layer, offset, k, v):

   Ring buffer:
     slot = write_ptr % W
     buf[slot] = (k, v)
     write_ptr++
     return buf[sorted_by_position]

   Contiguous:
     if full:
       shift buf[1:] -> buf[0:]      # O(W) compaction
     buf[end] = (k, v)
     return buf[0:valid]

3. Position IDs for attention:
     Use absolute positions from cache + new token position
     (RoPE relative distances are automatically correct)
```

## Limitations (honest assessment)

### Attention sink degradation

Naively dropping the first tokens in a sequence causes catastrophic quality loss. Xiao et al. (2023) [StreamingLLM](https://arxiv.org/abs/2309.17453) showed that the first few tokens act as **attention sinks** -- they accumulate disproportionate attention mass regardless of content because the softmax distribution must sum to 1, and early tokens absorb the "overflow" attention.

**What this means in practice:** A pure sliding window (as implemented here) evicts ALL old tokens equally, including sinks. Generation remains syntactically valid (no NaN, no garbage), but the model loses its "anchor" tokens, leading to:
- Topic drift (the model forgets what it was talking about)
- Factual errors about early-prompt content
- Slight increase in repetition

**The fix:** StreamingLLM keeps the first S tokens (typically 4) permanently in the cache alongside the most recent W-S tokens. Our `sink_aware_remap()` function implements this position strategy. A full implementation would modify the cache eviction policy to protect sink slots -- straightforward to add but beyond the scope of this project, which focuses on demonstrating the core eviction mechanics.

### Sliding window is lossy by design

A cache of window W attending over a prompt of length N > W fundamentally cannot reproduce the output of full-context attention. The model has lost access to tokens 0..N-W-1. This is not a bug -- it's the fundamental tradeoff of bounded-memory inference. The coherence tests demonstrate this explicitly: `test_logits_diverge_after_eviction` shows measurable logit differences, while `test_output_is_valid_tokens` confirms the output remains well-formed.

### CPU benchmark caveat

The benchmarks show contiguous compaction outperforming the ring buffer on CPU. This is because Python-level ring buffer operations (sort + gather) are slower than PyTorch's optimized `memcpy` for contiguous shifts. On GPU with CUDA kernels, the ring buffer's O(1) write would dominate the contiguous O(W) copy. The benchmark measures the Python implementation cost, not the hardware-native cost.

## Quick start

```bash
# Install
uv sync --extra dev

# Run tests (38 tests)
uv run --extra dev pytest

# Run with verbose output to see divergence analysis
uv run --extra dev pytest tests/test_coherence.py -v -s

# Run real-model coherence test (downloads Qwen2-0.5B)
uv run --extra dev pytest -m slow -v -s

# Run benchmark
uv run --extra dev python benchmarks/benchmark.py

# Type check & lint
uv run --extra dev mypy src/
uv run --extra dev ruff check src/ tests/ benchmarks/
```

## Test coverage

| Test file | Tests | What it proves |
|-----------|-------|----------------|
| `test_ring_buffer.py` | 11 | 3W tokens -> last W, position tracking, multi-layer consistency |
| `test_contiguous.py` | 11 | Same guarantees + contiguity assertion + matches ring buffer output |
| `test_position.py` | 12 | RoPE angle invariance, monotonic positions, all 3 remap strategies |
| `test_coherence.py` | 4+1 | Logit parity within window, divergence beyond, valid probabilities |

## Project structure

```
sliding-kv-cache/
|-- src/sliding_kv_cache/
|   |-- __init__.py           # Public API
|   |-- interface.py          # KVCache ABC (update_and_fetch contract)
|   |-- ring_buffer.py        # RingBufferKVCache (GPU variant)
|   |-- contiguous.py         # ContiguousSlidingKVCache (ANE variant)
|   +-- position.py           # Position remapping strategies
|-- tests/
|   |-- test_ring_buffer.py   # Ring buffer correctness
|   |-- test_contiguous.py    # Contiguous cache + cross-validation
|   |-- test_position.py      # Position/RoPE coherence proofs
|   +-- test_coherence.py     # Real model integration (Qwen2)
+-- benchmarks/
    +-- benchmark.py           # Ring buffer vs contiguous performance
```
