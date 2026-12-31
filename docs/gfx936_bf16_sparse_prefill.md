# gfx936 BF16 sparse prefill

The public entry point is `flash_mla.flash_mla_sparse_fwd`. Rebuild and install
the extension from this source tree before using the optimized implementation.
An older installed wheel continues to use its own kernels.

## Dispatch

The reuse-aware kernel is selected by default for:

- gfx936, BF16 Q/KV, 64 query heads and one KV head;
- QK and V dimensions of 512, physical index width of 640, SQ >= 512;
- both `attn_sink` and `topk_length` supplied;
- a positive finite softmax scale and its base-2 conversion;
- positive Q head and KV row strides below 8192 BF16 elements;
- the ordinary prefill layout accepted by the C++ interface, including unit
  last-dimension strides and correctly typed/device-local tensors.

This launches `gfx93::fwd::gfx936_reusewide_prefill_kernel`. Inside that kernel,
a reuse heuristic chooses between the resident-16 implementation and the
retained tile-64 implementation. The heuristic is tuned for sorted indices;
it does not sort the input or change which tokens participate in attention.
KV capacity and per-query valid lengths remain runtime values.

SQ 1 through 32 uses the small split-KV implementation for the same shape and
optional-argument conditions. SQ 33 through 511 retains the ordinary dispatch.
Other shapes or missing optional arguments retain their existing dispatch.
The sparse decode API `flash_mla_with_kvcache` has a separate dispatch and is
not redirected to the reuse-aware prefill kernel by this change.

`FLASH_MLA_DISABLE_PREFILL_REUSEWIDE` disables the reuse-aware dispatch whenever
the variable is present, including when its value is `0`. Leave it unset for
normal use. No opt-in environment variable is required.

## Index ordering and timing

For D512 on gfx936, the existing Python wrapper automatically sorts only when
both optional arguments are absent and KV capacity exceeds the index width.
It preserves index order when either `attn_sink` or `topk_length` is supplied.
The optimized dispatch therefore expects the caller to provide the sorted
indices used in performance comparisons; this change adds no automatic sort.
Unsorted inputs remain supported, with potentially different performance.

When `topk_length[row]` is smaller than 640, only that original prefix is
active. Sorting all 640 entries can move inactive entries into the prefix and
change the result. A caller sorting such an input must preserve the active
token set, for example by sorting each active prefix independently.

The reported R14/R15 kernel comparisons use identical, pre-sorted synthetic
indices. Sorting and index preparation are excluded. These measurements must
not be presented as end-to-end framework time including sorting, or as replay
of framework indices that have not been provided.

## Focused checks

On an otherwise idle gfx936 device, after building this tree:

```bash
python -m unittest discover -s tests -p test_gfx936_reusewide.py -v
python -m unittest discover -s tests -p test_gfx936_prefill_validity.py -v
```

The first test covers Graph replay with changing inputs and unsorted inputs
with full/partial active prefixes. The second covers the general and small
split-KV correctness contracts. Full project CI remains a separate check.
