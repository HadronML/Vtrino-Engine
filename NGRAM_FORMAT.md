# N-gram Contiguous-Row Safetensors Format (v1)

This document specifies the on-disk N-gram embedding table layout used by `Vtrino-V1-Flash` distributions and the common `vtrino_engine.ngram.MmapTable` reader contract.

## Manifest and Tensors

`ngram-manifest.json` in the distribution's `ngram/` directory contains:

- `schema_version`: integer `1`.
- `file`: `.safetensors` filename in the same directory (no path traversal or symlinks).
- `sha256`: lowercase 64-hex SHA-256 of the entire `.safetensors` file.
- `weight_key`: full parameter name ending in `.ngram_embedding.weight`.
- `rows`: padded row count (`320,001,536` for `Vtrino-V1-Flash`).
- `width`: row width in elements (`160` for `Vtrino-V1-Flash`).

Excluding optional `__metadata__`, the `.safetensors` file holds exactly two tensors:

1. `weight_key`: `F8_E4M3`, shape `[rows, width]`, C-contiguous rows (`1 byte/element`).
2. `<prefix>.weight_scale`: `F32`, shape `[1]`, finite positive global scale.

Raw FP8 bytes and the global scale are preserved without re-quantization (BF16 scales are promoted losslessly to F32). Hash multipliers, head offsets, and head sizes are stored alongside the regular model weights.

## Common Reader (`vtrino_engine.ngram.MmapTable`)

- Validates header shape/dtype, contiguity, non-overlapping spans, and file size, then verifies the full-file SHA-256 on the same file descriptor before creating a read-only `mmap`. Any runtime change to size/mtime/ctime is rejected (`BlockError`).
- `lookup(ids)` and `prefetch(ids)` return independent `uint8` arrays (never exposing live `mmap` views or internal cache rows). FP8 dequantization and PLE compute are performed by the backend; the reader itself never imports `torch` or `mlx`.
- Row IDs must be non-negative integers `< rows` (booleans, floats, out-of-range IDs, or exceeding `max_lookup_rows` are rejected).
- Within each lookup chunk, IDs are deduplicated and sorted ascending so contiguous misses are read together and scattered back to the requested order and shape.
- The payload LRU is bounded by `cache_bytes` (`0` disables the payload cache); metadata and OS page cache are accounted for separately in the memory capacity model (`config/memory.py`).
- Asynchronous prefetch uses one worker thread with at most one in-flight chunk; `close()` waits for completion before releasing `mmap`, `fd`, and cache storage.
- Default placement is `nvme` (memory-mapped on demand on both CUDA and Apple Silicon MLX).
