# Changelog

All notable changes to the Born ML Framework will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.25] - 2026-12-16

### Fixed

- **WebGPU `Sum` returned wrong results on the software adapter** for tensors of 1024 elements or more (TASK-181). The GPU reduction relies on workgroup memory shared across a barrier, which the gogpu/wgpu software backend did not implement before v0.34.8: up to wgpu v0.34.6 each invocation saw its own copy (a sum of 4096 ones came out as 16), and v0.34.7 refused the pipeline (fixed upstream in v0.34.8, included since the wgpu v0.35.11 bump in this release). Software is also what Born falls back to on machines without a usable GPU. The backend checks the sum kernels once, on the first large `Sum`, against a known input; if the pipeline is refused or the result is wrong, `Sum` runs on the CPU. A new test covers sizes across the workgroup boundary in both evaluation modes

### Changed

- Requires Go 1.27 or newer (was Go 1.26).
- **Dependencies updated** — gogpu/wgpu v0.35.11 (was v0.34.4), gogpu/gputypes v0.9.3, gogpu/naga v0.22.9, gogpu/gpucontext v0.32.3, go-webgpu/goffi v0.6.9, go-webgpu/webgpu v0.6.1, testify v1.12.1, x/sys v0.51.0. With wgpu v0.35 the backend no longer imports `hal/allbackends` (the software backend is registered by default), and the ADR-005 guard now forbids every `hal/` and `core/` import. CI tests stable Go and the `go.mod` minimum, and checks the README requirements line against `go.mod`.
- **WebGPU software backend through the public wgpu API** — `GOGPU_GRAPHICS_API=software` (and the automatic fallback) now gets the software adapter with `RequestAdapterOptions.ForceFallbackAdapter` instead of building a device from `wgpu/hal/software` via `NewDeviceFromHAL`. Born no longer imports `wgpu/hal` or `wgpu/core`; the blank `hal/allbackends` registration followed with the wgpu v0.35 bump (the backends are registered by default), and a test enforces it (ADR-005). The deprecated `wgpu.Backends*` aliases are replaced with `gputypes.Backends*`

## [0.9.24] - 2026-09-25

### Fixed

- **Autodiff backward root** — `tape.Backward` now roots at the loss tensor, not the last recorded op. Operations after loss (metrics, logging) no longer corrupt gradients (ADR-020 F5)
- **AutodiffBackend cache invalidation** — forwards `ClearInputBufferCache()` to inner backend; optimizer cache invalidation now reaches GPU backend through autodiff wrapper (ADR-020 F1)
- **GPU buffer deferred release** — `clearInputBufferCache` uses `DeferReleaseGPUBuffer` instead of immediate `Release()`, preventing panic when called from `optimizer.Step()` with pending GPU commands (R1)
- **SetTensor ownership** — takes ownership of tensor without Clone/AddRef, preventing GPU memory leak of all weights every training step (R2)
- **materializeForCPU** — reads GPU buffer via `ReadGPUBuffer` without calling `Realize()`, preventing stack overflow on chained backward ops like Conv2D→ReLU→Conv2D (R3)
- **Clone+AddRef lifecycle** — `RawTensor.Clone()` calls `AddRef()` through `BackendDataRefCounter` interface; `ReclaimMemory` uses `ForceRelease()` for all non-persistent entries (ADR-020 F3)
- **ReleaseGradients public API** — accepts optional backend parameter, actually releases GPU gradient buffers (ADR-020 F2)
- **MSELoss gradient flow** — uses `backend.Sum` + `backend.DivScalar` instead of CPU `.AsFloat32()` loop (ADR-020 F8)
- **RoPE gradient flow** — `applyRotation` rewritten with Chunk/Mul/Sub/Add/Cat tensor ops, all on autodiff tape (ADR-020 F7)
- **Conv2D/MaxPool2D backward GPU** — CPU fallback instead of `panic("not implemented")` (ADR-020 F9)
- **Subgroup shader tests** — skip when adapter lacks `FeatureSubgroupOperations` (wgpu v0.34.4 validates features at shader compile time)

### Added

- **Sum, Expand, Cast autodiff ops** — recorded on tape with proper backward; `loss = y.Sum()` now produces correct gradients (ADR-020 F6)
- **One-hot identity cache** — `sync.Map` cache per `(numClasses, dtype)`, caches the C×C identity per process (C×C-free one-hot via Gather still open) (ADR-020 F4)
- **Fable regression tests** — `TestRV_TrainingLoopMemory`, `TestRV_DiamondGraph`, `TestRV_Conv2DBackwardGPU`

### Changed

- **gogpu deps** — wgpu v0.30.35→v0.34.4, gputypes v0.5.1→v0.8.0, naga v0.18.0→v0.19.0, gpucontext v0.24.0→v0.31.3

## [0.9.23] - 2026-08-04

### Added

- **ARM64 NEON GEMM micro-kernel** — 4×8 register-blocked GEMM using VFMLA/VLD1/VLD1R/VST1 Plan 9 mnemonics. Runtime dispatch via `cpu.ARM64.HasASIMD`. Packed A/B panels, tile/tail/GEMV paths mirroring the AVX2 6×16 kernel ([#106](https://github.com/born-ml/born/issues/106), [#152](https://github.com/born-ml/born/pull/152))
- **ARM64 NEON element-wise ops** — Add/Sub/Mul/Div float32 via WORD-encoded FADD/FSUB/FMUL/FDIV (.4S vectors). Wired into existing SIMD function pointers with `simdMinLen=32` threshold ([#106](https://github.com/born-ml/born/issues/106), [#152](https://github.com/born-ml/born/pull/152))
- **WebGPU subgroup MatMul** — cooperative K-reduction using `subgroupAdd` across lanes. `@workgroup_size(32)`, runtime feature gate via `FeatureSubgroupOperations`. Scalar fallback on unsupported hardware ([#141](https://github.com/born-ml/born/issues/141), [#151](https://github.com/born-ml/born/pull/151))
- **WebGPU subgroup BatchMatMul** — same cooperative pattern with batch index via `wid.z` ([#141](https://github.com/born-ml/born/issues/141), [#151](https://github.com/born-ml/born/pull/151))
- **WebGPU subgroup Softmax** — three-phase cooperative: `subgroupMax` for max, `subgroupAdd` for exp-sum, per-lane normalize ([#141](https://github.com/born-ml/born/issues/141), [#151](https://github.com/born-ml/born/pull/151))
- **SIMD minimum slice-length threshold** — `simdMinLen=32` guard on all 47 SIMD dispatch sites. Below 32 elements, scalar loop runs ([#90](https://github.com/born-ml/born/issues/90), [#150](https://github.com/born-ml/born/pull/150))

### Changed

- **ADR-019: Opaque backend data** — removed all GPU knowledge from `internal/tensor/`. GPU data managed through opaque `backendData any` with `Materialize`, `BackendReleaser`, and `Materializer` interfaces. `LazyGPUData` moved to `internal/backend/webgpu/`. Zero `//go:build` tags in core tensor — WASM builds without stubs ([#126](https://github.com/born-ml/born/issues/126), [#149](https://github.com/born-ml/born/pull/149))

### Fixed

- **CPU hot paths** — eliminated per-element index math in reduce (innerOuter block iteration), scatter-add (pre-allocated buffer, allocs O(N)→O(1)), and batched broadcast matmul (precomputed offset table). All 8/8 tracking items complete ([#81](https://github.com/born-ml/born/issues/81), [#150](https://github.com/born-ml/born/pull/150))
- **WebGPU flaky tests** — eliminated all timing-dependent assertions across shared encoder, deferred staging, and encoder batch tests. Replaced with numerical correctness checks ([#149](https://github.com/born-ml/born/pull/149))

## [0.9.22] - 2026-08-03

### Fixed

- **WebGPU flaky tests** — removed timing-dependent `IsRealized()` assertions in deferred staging tests that failed under GPU driver load. Replaced with numerical correctness checks ([#146](https://github.com/born-ml/born/pull/146))

### Changed

- **gogpu/wgpu** v0.30.31 → v0.30.35, **gogpu/naga** v0.17.16 → v0.18.0, **gogpu/gpucontext** v0.23.0 → v0.24.0, **goffi** v0.6.2 → v0.6.3

## [0.9.21] - 2026-08-01

### Fixed

- **Flaky WebGPU test** — removed pre-readback `activeBatchCount() > 0` assertion in `TestSharedEncoder_FlushOnReadback` that raced under full test suite load. Post-readback assertion and numerical correctness checks remain ([#146](https://github.com/born-ml/born/pull/146))

### Changed

- **gogpu/wgpu** v0.30.30 → v0.30.31 (Metal checkptr fix — ObjC block callback trampolines no longer crash under `-race`)

## [0.9.20] - 2026-07-31

### Changed

- **gogpu/wgpu** v0.30.29 → v0.30.30

## [0.9.19] - 2026-07-30

### Added

- **GGUF tokenizer** — full tokenizer built from GGUF-embedded metadata arrays. Supports GPT-2 byte-level BPE and SentencePiece (greedy match). Pre-tokenization, special token handling, and byte-level encode/decode included. Public API: `tokenizer.NewGGUFTokenizer()` ([#140](https://github.com/born-ml/born/pull/140) by [@linkerlin](https://github.com/linkerlin))
- **GGUF array metadata** — `readArray()` now parses all 11 GGUF numeric element types via generic `readBinaryArray[T]`. Previously returned "unsupported" for arrays, blocking tokenizer vocabulary loading ([#140](https://github.com/born-ml/born/pull/140) by [@linkerlin](https://github.com/linkerlin))
- **CPU embedding fallback** — models whose embedding/LM-head weights exceed WebGPU's 256 MB buffer limit are automatically kept on CPU. Embedding lookup and final projection run as CPU matmul; all other layers stay on GPU ([#140](https://github.com/born-ml/born/pull/140) by [@linkerlin](https://github.com/linkerlin))
- **HeadDim from GGUF metadata** — `ConfigFromGGUF` reads `attention.key_length`/`attention.value_length` for models like Qwen2/MiniCPM5 where HeadDim ≠ HiddenSize/NumHeads. `KeyLength()`/`ValueLength()` helpers added to `gguf.File` ([#140](https://github.com/born-ml/born/pull/140) by [@linkerlin](https://github.com/linkerlin))
- **`BFloat16ToFloat32`** — IEEE 754 BF16→float32 conversion added to `internal/half`. Full test suite: normals, subnormals, signed zero, ±Inf, NaN ([#142](https://github.com/born-ml/born/pull/142) by [@amery](https://github.com/amery))
- **SafeTensors F16/BF16 widening** — `LoadTensor` now transparently widens F16 and BF16 tensors to float32 on load, matching GGUF loader behavior. Previously returned an error for half-precision tensors ([#142](https://github.com/born-ml/born/pull/142) by [@amery](https://github.com/amery))

### Fixed

- **SafeTensors reader hardening** — header offset validation rewritten: bounds-checked before allocation (prevents OOM on crafted offsets), `ReadAt` replaces `Seek+ReadFull` (concurrent-safe), negative/reversed/out-of-bounds offsets rejected. Security test suite added ([#142](https://github.com/born-ml/born/pull/142) by [@amery](https://github.com/amery))
- **Shape overflow guard** — `Shape.Validate()` now rejects shapes whose element count overflows `int` (e.g. `{4, 1<<62}`). Previously `NumElements()` silently wrapped to zero, enabling a crafted model file to create a tensor with a mismatched buffer ([#142](https://github.com/born-ml/born/pull/142) by [@amery](https://github.com/amery))

### Changed

- **gogpu/wgpu** v0.30.10 → v0.30.29, **gogpu/naga** v0.17.15 → v0.17.16, **gogpu/gpucontext** v0.21.0 → v0.23.0, **goffi** v0.5.6 → v0.6.2, **golang.org/x/sys** v0.46.0 → v0.47.0

## [0.9.18] - 2026-07-23

### Added

- **`nn.SaveTo`/`nn.LoadFrom`** — streaming Save/Load over `io.Writer`/`io.ReadSeeker` for HTTP responses, network connections, and in-memory buffers without touching disk. `nn.SaveToBytes` added as in-memory convenience. `LoadFromBytes` refactored as thin wrapper over `LoadFrom`. Serializer writer inverted onto `io.Writer`; `WriteTo` deduplication (~90 lines removed). Statement coverage 69.6% → 81.8% ([#133](https://github.com/born-ml/born/pull/133) by [@amery](https://github.com/amery))
- **Conv2D `StateDict`/`LoadStateDict`** — save and restore Conv2D parameters, following the same pattern as Linear. Includes `--out` flag in MNIST examples for model serialization. Example models migrated to public `nn`/`tensor` API ([#137](https://github.com/born-ml/born/pull/137) by [@bennibbelink](https://github.com/bennibbelink))

### Changed

- **`internal/half` package** — extracted `Float16ToFloat32` from `internal/gguf/dequant.go` into a shared leaf package. Groundwork for SafeTensors F16/BF16 and ONNX initializer support. Extended test suite with exact bit comparison, subnormals, signed zero, ±Inf, and NaN ([#136](https://github.com/born-ml/born/pull/136) by [@amery](https://github.com/amery))
- **CONTRIBUTING.md** — documented merge strategy (squash vs merge decision tree), updated Go version to 1.26+, added Build WASM to CI table ([#135](https://github.com/born-ml/born/pull/135))

## [0.9.17] - 2026-07-12

### Added

- **`nn.LoadFromBytes`** — load `.born` models from byte slices (`go:embed`, HTTP responses, database blobs). `BornReader` generalized from `*os.File` to `io.ReadSeeker` ([#122](https://github.com/born-ml/born/pull/122) by [@bennibbelink](https://github.com/bennibbelink))

### Changed

- **`nn.Save`/`nn.Load`** — public functions now forward to `internal/nn` implementation, eliminating duplicated open/close/write logic. Consistent error context wrapping ([#128](https://github.com/born-ml/born/pull/128) by [@amery](https://github.com/amery))

### Fixed

- **WASM build** — `GOOS=js GOARCH=wasm go build ./...` now compiles cleanly. Added platform stubs for `LazyGPUData` and `mmap`, removed incorrect `!wasm` constraint from pure Go tensor ops, excluded ONNX public API on WASM (matches internal package). Added WASM build check to CI ([#123](https://github.com/born-ml/born/issues/123), reported by [@bennibbelink](https://github.com/bennibbelink))
- **`nn` close errors** — all save/load functions (`Save`, `Load`, `LoadFromBytes`, `Checkpoint.Save`, `LoadCheckpoint`) now surface `Close()` errors via named returns. Previously, close errors were silently discarded ([#127](https://github.com/born-ml/born/pull/127) by [@amery](https://github.com/amery), [#130](https://github.com/born-ml/born/pull/130))

## [0.9.16] - 2026-07-08

### Changed

- **gogpu/wgpu** v0.30.9 → v0.30.10

## [0.9.15] - 2026-07-04

### Added

- **SIMD ReLU** — AVX + AVX-512 branchless max(0, x). Up to 22.9× speedup ([#119](https://github.com/born-ml/born/pull/119) by [@bennibbelink](https://github.com/bennibbelink))
- **SIMD Exp** — Cephes/SLEEF minimax polynomial with FMA Horner evaluation. AVX2+FMA. Edge-domain scalar fallback for numerical stability. Up to 813× vs scalar `math.Exp` ([#119](https://github.com/born-ml/born/pull/119) by [@bennibbelink](https://github.com/bennibbelink))
- **SIMD Sigmoid** — `1/(1+exp(-x))` composing per-vector SIMD Exp. AVX2+FMA. Up to 726× ([#119](https://github.com/born-ml/born/pull/119) by [@bennibbelink](https://github.com/bennibbelink))
- **SIMD SiLU** — `x*sigmoid(x)` composing per-vector SIMD Exp. AVX2+FMA. Up to 600× ([#119](https://github.com/born-ml/born/pull/119) by [@bennibbelink](https://github.com/bennibbelink))
- Exp fuzz tests with domain-specific seed corpus (ln2 boundaries, overflow/underflow edges, subnormals)

### Changed

- **gogpu/wgpu** v0.30.7 → v0.30.9
- **goffi** v0.5.5 → v0.5.6 (callback stack-move corruption fix)
- `activation.go` → `softmax.go` (Softmax was the only remaining activation)

## [0.9.14] - 2026-06-29

### Added

- **SIMD Sign** — branchless AVX/AVX2/AVX-512 sign for float32/float64/int32/int64/uint8. NaN preservation via mask+merge. Up to 19.5× speedup ([#117](https://github.com/born-ml/born/pull/117) by [@bennibbelink](https://github.com/bennibbelink))

### Changed

- **gogpu/wgpu** v0.30.5 → v0.30.7
- **gogpu/gputypes** v0.5.0 → v0.5.1

## [0.9.13] - 2026-06-27

### Added

- **Linux WebGPU backend** — widen `//go:build windows` → `windows || linux` across 39 files. GPU backend now compiles and runs on Linux via Vulkan HAL. Tested on Intel Arc (Mesa anv) ([#114](https://github.com/born-ml/born/pull/114) by [@amery](https://github.com/amery))
- **SIMD Sum** — AVX/AVX2/AVX-512 reduction with 8 accumulators + tree reduction for float32/float64/int32/int64. Up to 16.4× speedup on large arrays. Benchmark refactor with multi-size + MB/s reporting ([#115](https://github.com/born-ml/born/pull/115) by [@bennibbelink](https://github.com/bennibbelink))

### Changed

- **gogpu/wgpu** v0.30.4 → v0.30.5

## [0.9.12] - 2026-06-24

### Changed

- **gogpu/wgpu** v0.30.1 → v0.30.4 (Metal stencil state fix, SPIR-V hyperbolic math & integer clamp)
- **goffi** v0.5.3 → v0.5.5 (transitive via wgpu)
- **stretchr/objx** v0.5.2 → v0.5.3 (transitive via testify)

## [0.9.11] - 2026-06-24

### Added

- **ONNX Resize operator** — nearest + bilinear interpolation, 4 coordinate transform modes (half_pixel, asymmetric, align_corners, pytorch_half_pixel), 4 nearest sub-modes, scales and sizes inputs. Unblocks YOLOv5/v8 and vision models with upsampling layers. 57 ONNX operators total ([#111](https://github.com/born-ml/born/issues/111))
  - 15 tests covering upsample, downsample, identity, non-power-of-2 scales, multi-batch, error cases
  - ADR-018: architecture follows pool_ops pattern (direct float32 computation, no Backend changes)
- **Tolerance package** — `internal/tolerance` for approximate floating-point equality with Burn-aligned RelAbs formula, input validation, NaN/Inf handling. Replaces ad-hoc `maxDiff` checks in SIMD tests ([#107](https://github.com/born-ml/born/pull/107) by [@bennibbelink](https://github.com/bennibbelink))
  - Three modes: Abs, Rel, RelAbs (combined, default)
  - `AssertAllApproxEqual` for slice comparisons
  - Edge-case tests: MinFloat, Large, negative values, NaN, Inf
- **SIMD fuzz tests** — 14 fuzz targets for inplace element-wise ops (float32/64, int32/64) with IEEE 754 edge-case seed corpus. Table-driven refactor: 44 test functions → 8 ([#109](https://github.com/born-ml/born/pull/109) by [@bennibbelink](https://github.com/bennibbelink))
- **GetAttrFloats** helper for ONNX attribute access (completes the accessor set)

## [0.9.10] - 2026-06-17

### Added

- **AVX2 3x3 depthwise convolution kernel** — avo-generated, 9 taps broadcast into persistent YMM registers, 11.6x geomean speedup over Go kernel ([#103](https://github.com/born-ml/born/pull/103) by [@tphakala](https://github.com/tphakala))
- **AVX2 pow(x,c) kernel** — Cephes exp·ln composition (~4 ULP), for ONNX Pow with scalar exponent. BirdNET sigmoid/exp hot path 6.58% → ~1% ([#104](https://github.com/born-ml/born/pull/104) by [@tphakala](https://github.com/tphakala))

## [0.9.9] - 2026-06-17

### Changed

- **Conv im2col scratch pooling** — `sync.Pool` for colBuf and matOut buffers, eliminating per-call heap allocation and `runtime.memclr` overhead ([#101](https://github.com/born-ml/born/pull/101) by [@tphakala](https://github.com/tphakala))
  - Generic `poolScratch[T]` helper with grow-in-place capacity
  - Poisoned-overwrite test proves full overwrite safety
  - Zero-alloc conv forward pass on warm pool

## [0.9.8] - 2026-06-17

### Changed

- **Conv im2col GEMM routing** — regular convolutions now route through the AVX2+FMA GEMM kernel via colBuf transpose ([#99](https://github.com/born-ml/born/pull/99) by [@tphakala](https://github.com/tphakala))
  - 16–22x faster per conv call on BirdNET shapes
  - Pooled transpose buffer (`sync.Pool`) — zero allocation overhead
  - Tiny depthwise-style calls (cOut=1, small colHeight) stay on scalar path

## [0.9.7] - 2026-06-17

### Added

- **AVX2+FMA GEMM kernel** — avo-generated 6x16 register-blocked micro-kernel, default-buildable, always-on dispatch via `golang.org/x/sys/cpu` ([#96](https://github.com/born-ml/born/pull/96) by [@tphakala](https://github.com/tphakala))
  - BirdNET v2.4: scalar 1450ms → 408ms per inference (3.55x end-to-end)
  - Per-kernel: up to 29x on large GEMM shapes (512×512×512)
  - 1x16 remainder/GEMV path — no shape falls to scalar inner loop
  - Allocation-free via pooled packing scratch (`sync.Pool`)
  - Three-layer coexistence: vendored asm (default) / archsimd (GOEXPERIMENT) / scalar
- **AVX2 vectorized sigmoid** — Cephes expf approximation (~1 ULP), for Sigmoid and SiLU ([#97](https://github.com/born-ml/born/pull/97) by [@tphakala](https://github.com/tphakala))
  - BirdNET: sigmoid/exp hot path 18% → 3% of inference time
  - SiLU fast path: `sigmoid(x)` then `out *= x` — avoids double computation
  - Scalar tail for non-8-aligned lengths

### Contributors

- [@tphakala](https://github.com/tphakala) — AVX2+FMA GEMM kernel, vectorized sigmoid/SiLU

## [0.9.6] - 2026-06-17

### Added

- **ONNX Conv operator** — grouped convolution, depthwise, asymmetric pads, bias ([#77](https://github.com/born-ml/born/pull/77) by [@tphakala](https://github.com/tphakala))
- **ONNX MaxPool and AveragePool operators** — kernel_shape, strides, pads, count_include_pad ([#75](https://github.com/born-ml/born/pull/75) by [@tphakala](https://github.com/tphakala))
- **ONNX Pow and ReduceMean/Max/Min operators** — multi-axis reduction, keepdims, noop_with_empty_axes ([#74](https://github.com/born-ml/born/pull/74) by [@tphakala](https://github.com/tphakala))
- **SIMD element-wise arithmetic** — AVX/AVX2/AVX-512 for Add, Sub, Mul, Div across float32, float64, int32, int64 ([#72](https://github.com/born-ml/born/pull/72) by [@bennibbelink](https://github.com/bennibbelink))
  - 3.5–5.4x speedup (float32), 1.8–2.3x (float64), 2.9–4.9x (int32), 1.6–2.5x (int64)
  - Runtime CPU detection via `archsimd`, 28 correctness tests + 56 benchmarks
- **ONNX operators**: 49 → 56 registered operators

### Fixed

- **Slice off-by-one** on full-axis reverse with negative step ([#76](https://github.com/born-ml/born/pull/76) by [@tphakala](https://github.com/tphakala))
- **Gather negative index normalization** — ONNX spec compliance for negative indices ([#85](https://github.com/born-ml/born/pull/85) by [@tphakala](https://github.com/tphakala))
- **Conv auto_pad=VALID** now forces zero pads per ONNX spec ([#77](https://github.com/born-ml/born/pull/77))
- **Conv padNCHW** propagates `x.Device()` and `x.DType()` instead of hardcoded CPU/Float32 ([#77](https://github.com/born-ml/born/pull/77))

### Changed

- **Chunk/Cat** — contiguous block copies instead of per-element scatter ([#82](https://github.com/born-ml/born/pull/82) by [@tphakala](https://github.com/tphakala))
- **Broadcast indexing** — incremental odometer instead of per-element division/modulo ([#83](https://github.com/born-ml/born/pull/83) by [@tphakala](https://github.com/tphakala))
- **Gather** — block-copy instead of per-element coordinate math ([#85](https://github.com/born-ml/born/pull/85) by [@tphakala](https://github.com/tphakala))
- **TransposeAxes** — incremental index walk instead of per-element coordinate math ([#86](https://github.com/born-ml/born/pull/86) by [@tphakala](https://github.com/tphakala))
- **Depthwise conv** — direct kernel instead of per-channel im2col+GEMM, 3x3 unrolled path ([#87](https://github.com/born-ml/born/pull/87) by [@tphakala](https://github.com/tphakala))
- **1x1 conv** — direct matmul fast path bypassing im2col for pointwise convolutions ([#88](https://github.com/born-ml/born/pull/88) by [@tphakala](https://github.com/tphakala))
- **Broadcast multiply** — structured fast paths for trailing-run and leading-tile patterns ([#89](https://github.com/born-ml/born/pull/89) by [@tphakala](https://github.com/tphakala))

### Contributors

- [@tphakala](https://github.com/tphakala) — 12 PRs: ONNX Conv/Pool/Reduce/Pow, Slice fix, depthwise/1x1 conv, Chunk/Cat/Broadcast/Gather/Transpose perf
- [@bennibbelink](https://github.com/bennibbelink) — SIMD element-wise arithmetic (AVX/AVX2/AVX-512)

## [0.9.5] - 2026-06-16

### Changed

- **wgpu upgraded** v0.30.0 → v0.30.1
- **gpucontext** v0.21.0 added as transitive dependency (via wgpu) — foundation for future gogpu/compute integration (ADR-008)

## [0.9.4] - 2026-06-15

### Changed

- **wgpu upgraded** v0.29.16 → v0.30.0 — gpucontext integration, API stabilization

## [0.9.3] - 2026-06-15

### Changed

- **wgpu upgraded** v0.29.0 → v0.29.16 — HAL wrapper stubs for all build targets (fixes `-tags=rust` compilation)
- **naga upgraded** v0.17.13 → v0.17.15
- **Dependencies**: regexp2 v1.12.0, golang.org/x/sys v0.46.0, go-webgpu/goffi v0.5.3

## [0.9.2] - 2026-06-15

### Fixed

- **LLaMA Forward signature** — `interface{ Clear() }` → `generate.KVCache`. Model now correctly satisfies `generate.LLMModel` interface ([#68](https://github.com/born-ml/born/issues/68))
- **LLaMA Release()** — properly releases all GPU buffers for model parameters (Embed, Layers, Norm, Head). Previously missing — README example `defer model.Release()` was broken ([#68](https://github.com/born-ml/born/issues/68))

### Added

- **Compile-time LLMModel check** — `var _ generate.LLMModel = (*Model[...])(nil)` prevents future interface drift
- **6 enterprise tests** — Release safety (double-free), KV cache incremental decoding, deterministic forward, NaN/Inf check, cache Clear + layer count
- **Open Collective sponsorship** — badges in README, Sponsors/Backers section, FUNDING.yml (org-level)

## [0.9.1] - 2026-05-27

### Added

- **GPU shared encoder accumulator** ([ADR-012](docs/dev/architecture/ADR-012-gpu-encoder-batching-buffer-cache.md))
  - One CommandEncoder for N compute passes instead of N encoders
  - 128 Finish() calls → 1 per batch. GPU utilization 55% → 70-80%
  - All 15 lazy ops simplified via `addComputePassToEncoder` (-456 lines)
- **GPU input buffer cache** — `getOrCreateInputBuffer`: tensor→GPU buffer identity mapping, weight matrices uploaded once
- **`Tensor.Persist()` / `Unpersist()` API** — marks GPU tensors to survive `ReclaimMemory` between training steps (carry state, rotary embeddings, model buffers)
- **GPU training example** (`examples/gpu-training/`) — MLP on synthetic data, 77.8 steps/sec
- **LazyMode for 11 ops** — Embedding, Cast, Or, And, Not, Eq, Ne, Ge, Le, Greater, Less — eliminates last CPU readbacks in forward pass
- **TieredPool with device limits** (ADR-017) — 12 log-spaced buckets from `device.Limits()`, budget enforcement, onOOM callback
- **FlushGPU + ReclaimMemory proxy** on AutodiffBackend
- **40 new tests** — 17 shared encoder/buffer cache, 12 pool, 11 activation (Sigmoid, Tanh, SiLU, Log forward+backward)
- **GPU training regression test** — 20-step MLP OOM test

### Changed

- **SumDim/MeanDim backward** — migrated from CPU broadcastTo/unsqueezeDim to `backend.Expand`/`backend.Reshape` (ADR-009 partial, -70 lines CPU code)
- **Sigmoid/Tanh backward** — zero CPU allocation via scalar ops composition (ADR-009)
- **CrossEntropy forward** — composed via backend ops, eliminates CPU readback
- **All 42 AutodiffBackend methods** now delegate to `b.inner.XXX()` (TASK-149/150) — zero CPU bypass in forward pass
- **Pool cleanup threshold** — gpuPoolFreeThresh 5→2 for faster deallocation of unused pages
- **wgpu upgraded** v0.28.11 → v0.29.0 (triple-backend: Pure Go / Rust / WASM)

### Fixed

- **GPU buffer leak** — `TieredPool.Release()` silently ignored non-pool buffers (params, uniforms, transient inputs). 43K buffers leaked per step. Now properly calls `buffer.Release()` for non-pool buffers
- **Carry state crash** — `ReclaimMemory()` destroyed model-level persistent tensors between training steps. Fixed via Persist/Unpersist lifecycle
- **GPU batched dispatch** — auto-flush pending command buffers every 128 dispatches. Prevents Windows TDR timeout (VK_ERROR_DEVICE_LOST) on integrated GPUs
- **Adam.Step in NoGrad** — prevents optimizer ops from recording on autodiff tape
- **Backward stop recording** — prevents ClearTape from killing optimizer moments
- **DeferReleaseGPUBuffer** — returns to pool immediately when no encoder active
- **backend.Release** — drains liveGPU + flushes pending, zero GC warnings on shutdown
- **Pool bucket cap** at MaxBufferSize from device limits

## [0.9.0] - 2026-05-17

### Added

- **CPU parallel BatchMatMul** — `sync.WaitGroup` + goroutines across batch dimension
  - Threshold: B ≤ 4 → sequential, B > 4 → parallel (`runtime.NumCPU()` workers)
  - All 4 variants: Float32, Float64, BroadcastFloat32, BroadcastFloat64
  - Fixed race condition: capped slice prevents overlapping zero-init across goroutines
- **CPU cache-tiled blocked MatMul** — 3-5x speedup for large matrices
  - i-block→k-block→j-block loop order (sequential B-matrix access)
  - Block sizes: 64 (float32, 16KB L1), 32 (float64, 8KB L1)
  - Threshold: m×n×k < 262K → naive fallback (overhead > benefit)
  - Micro-kernel extracted for compiler inlining
- **AVX2 SIMD MatMul micro-kernel** via Go 1.26 `goexperiment.simd`
  - `simd/archsimd`: LoadFloat32x8, BroadcastFloat32x8, MulAdd (FMA)
  - 4-row × 16-wide register block, zero allocations
  - Benchmark: 128×128 micro-kernel 3693 → 1058 ns/op (**3.49x**)
  - Build tag: `//go:build amd64 && goexperiment.simd` + scalar fallback
  - 13 correctness subtests
- **GPU batched dispatch** — queue lazy ops, single `queue.Submit` on Data() access
  - `finishAndQueueLazy` queues command buffers instead of immediate Submit
  - `flushCommands` submits all pending in single variadic `queue.Submit(cmdBufs...)`
  - All GPU resources (buffers + bind groups) kept alive via `lazyResources` until after Submit
  - Before: 50+ Submits per transformer forward pass (~25ms overhead). After: 1 Submit per readback
- **Embedding backward tests** — 5 tests covering 1D/2D shapes, duplicate indices, gradient flow, MulScalar chain
- **Go 1.26** — minimum Go version updated from 1.25 to 1.26 for `simd/archsimd` support

### Fixed

- **GPU batched dispatch**: bind groups and input buffers kept alive until after queue.Submit (BUG-LAZY-DEFER-RELEASE for all resource types)
- **GPU buffer copy**: `copyGPUBuffer` flushes pending commands + Poll before copy (prevents reading unsubmitted staging data)

## [0.8.3] - 2026-05-16

### Added

- **WebGPU GPU compute shaders for SelectAdd/ScatterAdd** — eliminates CPU-fallback bottleneck
  - SelectAdd: per-destination-row WGSL shader, no f32 atomics required
  - ScatterAdd: per-destination-element WGSL shader, supports up to 6D tensors
  - Results stay on GPU as lazy tensors — no GPU→CPU readback for intermediate backward results
  - Before: 27K ReadGPUBuffer calls per HRM backward step. After: 1 GPU dispatch each
  - HRM training: step time reduced from minutes to seconds
  - 13 GPU tests with CPU-GPU numeric parity verification
  - CPU fallback retained for non-lazy mode and unsupported dtypes
- `BORN_DEBUG_GPU=1` environment variable for diagnostic stderr logging of ReadGPUBuffer Poll/Map calls

### Fixed

- **WebGPU ReadGPUBuffer**: 10s timeout on `buffer.Map()` to prevent infinite hang if staging buffer is in invalid state

## [0.8.2] - 2026-05-16

### Added

- `SelectAdd` backend operation — scatter-add with 1-D indices (Embedding backward)
  - CPU: all dtypes with flat-index computation, 7 tests
  - WebGPU: CPU-data fallback (f32 atomics not in WGSL core spec)
- `ScatterAdd` backend operation — scatter-add with N-D indices (Gather backward)
  - CPU: all dtypes, validates shapes and index bounds
  - WebGPU: CPU-data fallback
- `MulScalarOp`, `AddScalarOp`, `SubScalarOp`, `DivScalarOp` autodiff operations
  - All four scalar ops now record on the gradient tape
  - Previously scalar ops were proxy-only — gradients did not flow through them

### Fixed

- **Tokenizer**: HuggingFace tokenizer now applies normalizer from tokenizer.json
  - SentencePiece models (LLaMA, Mistral) require Prepend+Replace normalizer to map spaces to `▁` (U+2581)
  - Without normalization, every token was wrong ("The" → ID 1576 instead of "▁The" → ID 450)
  - Supported normalizers: Sequence, Prepend, Replace, Lowercase, Strip
  - 13 new tests for normalizer parsing and word splitting
- **Autodiff**: Scalar ops (MulScalar, AddScalar, SubScalar, DivScalar) not recorded on gradient tape
  - Embedding weights received zero gradients when scaled by `embedScale * tokenEmbedding`
  - All models using `MulScalar` in forward pass had broken gradient flow

### Changed

- **Autodiff backward ops**: Migrated 7 ops from CPU-fallback to forward composition ([ADR-009](docs/dev/architecture/ADR-009-backward-ops-composition.md))
  - SiLU, Log, ReLU, CrossEntropy, MeanDim, Embedding, Gather backward now use backend ops only
  - Tensors never leave the GPU during backward pass (eliminates GPU→CPU readback)
  - Helper functions (`sumAll`, `sumAlongDimension`, `negateGradient`) now delegate to backend
  - Follows Burn (Rust) reference architecture: all gradients via forward ops composition
  - Net -835 lines of CPU-only backward code replaced by backend-delegated operations

## [0.8.1] - 2026-05-15

### Added

- `models/llama`: New LLaMA model package with GGUF loading and injectable attention
  - `Model[B]`, `Layer[B]`, `NewModel`, `NewModelCache` — full transformer decoder
  - Grouped-Query Attention (GQA) with RoPE (rotate-half convention)
  - SwiGLU FFN, RMSNorm, incremental KV-cache decoding
  - `WithAttentionFunc` option for runtime attention replacement (Flash Attention, etc.)
  - `Layer.DebugForward` returns attn and FFN contributions for diagnostics
  - `LoadGGUF(path, backend)` — loads Q4_K, Q5_K, Q6_K, Q8_0, F16, F32 weights from GGUF files
  - Implements `generate.LLMModel` interface — drop-in for `generate.TextGenerator`
  - Tested with TinyLlama-1.1B-Q8_0: Paris top-1 answer confirmed
  - Note: Q4_K_M (4-bit) requires quantized matmul for correct inference; Q8_0 (8-bit) works with full dequantization
- `loader`: Public API for model loading (`LoadGGUF`, `LoadSafeTensors`)
  - Namespace-clean: `loader.LoadGGUF(path, backend)` at module root
- `nn.SetSeed(seed)` / `nn.ResetSeed()` for reproducible weight initialization
  - Seeds both nn (Xavier, Embedding) and tensor (Randn, Rand) random sources
  - Thread-safe (sync.Mutex per package)
  - Enables deterministic model creation for experiments and testing
  - Public API: `nn.SetSeed(42)` before `nn.NewLinear(...)` guarantees identical weights
- `Clamp` element-wise tensor operation ([#61](https://github.com/born-ml/born/pull/61) by [@bennibbelink](https://github.com/bennibbelink))
  - Restricts values to `[min, max]` range
  - CPU: `int32`, `int64`, `float32`, `float64`
  - WebGPU: `float32`, `int32` (dedicated WGSL `clamp()` shader)
  - Autodiff backward: gradient masked by `min <= x <= max`
  - Panics on NaN bounds (float types)
  - `minBound > maxBound` → all values set to `maxBound` (matches PyTorch)
- `internal/loader`: `GGMLMapper` — maps GGUF-native (`blk.{i}.*`) tensor names to Born standard names
  - `DetectNaming` identifies HuggingFace vs GGML weight naming conventions automatically
  - `GetMapperForNaming` selects the correct mapper from a weight name sample

### Fixed

- **RoPE**: Fixed rotate-half convention (was interleaved, caused incorrect positional encoding for LLaMA)
  - Interleaved: `[-x1, x0, -x3, x2, ...]` — wrong for LLaMA/HuggingFace models
  - Rotate-half: `[-xn, x0, ..., -x2n, xn+1, ...]` — correct convention now implemented
- **GGUF Q4_K / Q5_K**: Correct scale unpacking algorithm
  - `sc[0..7]` extracted from low 6 bits of scale bytes (was reading wrong bit positions)
  - `m[0..7]` (minimum values) correctly assembled from high 2 bits + low nibble pattern
- **GGUF Float16**: Correct subnormal handling in `Float16ToFloat32`
  - Subnormals (`exp==0, mantissa!=0`) now expand correctly to `(-1)^sign * 2^-14 * mantissa/1024`
  - Previously treated subnormals as zero, silently corrupting F16 model weights
- **GGUF loader**: GGML tensor naming support (`blk.{i}.*` format)
  - Files produced by llama.cpp use GGML names; Born previously only handled HuggingFace names
  - Weight routing now correctly maps `blk.0.attn_q.weight → layers.0.attn.q.weight`
- **LLaMA loader**: Tied embeddings — `lm_head.weight` is now copied from `embedding.weight`
  when absent in the GGUF file (standard for TinyLlama, LLaMA-2, etc.)

### Changed

- **WebGPU SiLU**: SiLU activation shader connected to backend (`ops.go` now exposes `SiLU` method)
  - Previously the WGSL shader existed but was unreachable; now fully wired
- **gogpu/wgpu**: upgraded v0.26.8 → v0.27.5

## [0.8.0] - 2026-04-26

### Changed

- **WebGPU backend migrated from go-webgpu to gogpu/wgpu** ([#40](https://github.com/born-ml/born/issues/40))
  - Replaced `github.com/go-webgpu/webgpu` with `github.com/gogpu/wgpu` v0.26.8 (pure Go, zero CGO)
  - **No more shared library dependency** — no `.dll`/`.so`/`.dylib` downloads needed
  - True single binary deployment: `go build` produces executable with GPU support built in
  - Vulkan primary compute backend — stable across all platforms and GPU vendors
  - WGSL shaders unchanged — full backward compatibility
  - Fixed: PipelineLayout kept alive for Vulkan SetBindGroup (was freed prematurely)
  - Fixed: lazy ops immediate submit (prevents buffer lifetime issues with DestroyQueue)
  - Fixed: lazy chain `copyGPUBuffer` immediate submit (prevents stale data in chained ops)
  - Fixed: `runtime.KeepAlive` guards prevent GC finalizer races on GPU buffers
  - Fixed: `Poll(PollWait)` in Release() ensures GPU idle before resource destruction
  - All 105 GPU tests pass, validated with real model training (HRM, 20 epochs, 0 crashes)

### Added

- `Sign` and `Abs` element-wise tensor operations — full vertical slice ([#59](https://github.com/born-ml/born/pull/59) by [@bennibbelink](https://github.com/bennibbelink))
  - `Backend.Sign` / `Backend.Abs` interface methods
  - CPU implementation with per-type helpers: `uint8`, `int32`, `int64`, `float32`, `float64`
  - Integer `Abs` uses two's-complement wraparound semantics (`abs(MinInt) == MinInt`), matching Burn / NumPy / PyTorch
  - WebGPU implementation (float32 only, with dtype guards)
  - Autodiff support: `SignOp` (zero gradient) and `AbsOp` (grad × sign)
  - Mock backend, public `Tensor.Sign()` / `Tensor.Abs()` API
  - Comprehensive tests including NaN, ±Inf, `MinInt`/`MaxInt` edge cases

## [0.7.16] - 2026-04-10

### 🎉 Community Contributions — @gmohmad & @bennibbelink

Third external contributor [@gmohmad](https://github.com/gmohmad) with 5 PRs! Plus continued work from [@bennibbelink](https://github.com/bennibbelink).

**Added**:
- ONNX `LayerNormalization` operator with new `normalization_ops.go` category ([#47](https://github.com/born-ml/born/pull/47) by @gmohmad)
- `BroadcastShapesMatMul` — NumPy-style broadcasting for batched matrix multiplication ([#49](https://github.com/born-ml/born/pull/49) by @gmohmad)
- `BatchMatMul` now supports 2D×3D, singleton batch dims, multi-dim broadcasting
- ONNX `MatMul` auto-delegates to `BatchMatMul` for >2D inputs
- `tensor.BroadcastShapesMatMul` public API
- ONNX `AttributeProto` tensor attribute (field 5) parsing ([#53](https://github.com/born-ml/born/pull/53) by @gmohmad)

**Fixed**:
- `Squeeze` scalar handling: returns `Shape{}` (scalar) instead of `Shape{1}` (1D) ([#50](https://github.com/born-ml/born/pull/50) by @gmohmad)
- ONNX `AttributeProto` parser: correct protobuf field numbers, non-packed encoding support ([#53](https://github.com/born-ml/born/pull/53) by @gmohmad)
- CPU backend: prevent inplace mutation when operands alias — `Mul(x,x)` no longer corrupts input ([#55](https://github.com/born-ml/born/pull/55), fixes [#45](https://github.com/born-ml/born/issues/45), reported by @gmohmad)
- CI: added `test` gate job for branch protection required check ([#52](https://github.com/born-ml/born/pull/52))

**Refactored**:
- `ConvDims` and `PoolDims` parameter structs to reduce argument counts in conv2d/maxpool2d ([#46](https://github.com/born-ml/born/pull/46) by @bennibbelink)
- Moved `ConvDims`/`PoolDims` to `internal/tensor/` shared package, eliminating autodiff→cpu cross-dependency (fixes [#48](https://github.com/born-ml/born/issues/48))
- Extracted 14 helper functions from conv2d/maxpool2d inner loops (fixes [#17](https://github.com/born-ml/born/issues/17)) — compiler-inlined, Conv2D batch path ~28% faster

**Added** (PR #56 by @gmohmad):
- ONNX comparison operators: Greater, GreaterOrEqual, Less, LessOrEqual
- ONNX logical operators: Not, And, Or, Xor (new `logical_ops.go`)
- ONNX Erf operator
- Broadcasting for boolean ops (Or, And) and all comparison ops in CPU backend

**Fixed** (PR #56 by @gmohmad):
- Updated `onnx/onnx.go` doc comment to match all registered operators (fixes [#43](https://github.com/born-ml/born/issues/43))

**ONNX operators**: 39 → 49

---

## [0.7.15] - 2026-04-07

### 🎉 Community Contribution — Erf Operator

Second external contribution! Thanks to [@bennibbelink](https://github.com/bennibbelink).

**Added**:
- `Erf` (error function) operator — full vertical slice across the entire stack
- Backend interface: `Erf(x *RawTensor) *RawTensor`
- CPU backend: `math.Erf` for float32/float64
- WebGPU backend: Abramowitz & Stegun polynomial approximation shader
- Autodiff: backward pass with correct derivative `2/√π · exp(-x²)`
- Mock backend, Tensor API (`tensor.Erf()`)
- Comprehensive tests: forward + backward, float32/float64, edge cases (Inf, NaN)

**Links**:
- PR: [#37](https://github.com/born-ml/born/pull/37) by @bennibbelink

---

## [0.7.14] - 2026-03-04

### 🎉 Community Contribution — ONNX Equal Operator

First external contribution! Thanks to [@jsully1720](https://github.com/jsully1720).

**Added**:
- ONNX `Equal` operator — binary element-wise comparison returning bool tensor
- New `comparison_ops.go` category for ONNX comparison operators
- `registerComparisonOps()` wired into operator registry

**ONNX operators**: 38 → 39

**Links**:
- PR: [#34](https://github.com/born-ml/born/pull/34) by @jsully1720
- Issue: [#35](https://github.com/born-ml/born/issues/35)

---

## [0.7.13] - 2026-03-02

### 🔧 Dependencies Update

Update WebGPU backend to v0.4.1 with critical ABI compliance fixes.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.4.0 → **v0.4.1**
- `go-webgpu/goffi` v0.4.0 → **v0.4.1** (indirect)

**Upstream Bug Fixes (ABI compliance)**:
- Float32 encoding: correct XMM bit patterns via `math.Float32bits`
- AMD64 Unix stack: arguments beyond 6 GP registers properly pushed to stack
- ARM64 Unix stack: arguments beyond 8 GP registers correctly spilled to stack
- AMD64 struct returns (9-16 bytes): RAX+RDX register pair properly assembled
- AMD64 sret pointer: structs > 16 bytes use caller buffer as first argument (RDI)
- ARM64 HFA spilling: Homogeneous Floating-Point Aggregate overflow follows AAPCS64

**Upstream Enhancements**:
- `runtime.KeepAlive` prevents GC of argument pointers during FFI calls
- `ErrTooManyArguments` overflow detection for calls exceeding 15 arguments

**Impact**: Critical ABI correctness fixes for multi-platform GPU backend reliability.

**Links**:
- Upstream release: [go-webgpu v0.4.1](https://github.com/go-webgpu/webgpu/releases/tag/v0.4.1)

---

## [0.7.12] - 2026-02-27

### 🔧 Dependencies Update

Update WebGPU backend to v0.4.0 with FFI hardening and improved library loading.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.3.2 → **v0.4.0**

**Upstream Improvements**:
- Null handle guards on 27 public FFI methods — prevents SIGSEGV on nil/released objects
- `ptrFromUintptr` helper — eliminates all `go vet` unsafe.Pointer warnings
- `WGPU_NATIVE_PATH` env var for custom wgpu-native library path
- `loadLibrary` returns `(Library, error)` with proper error propagation
- Windows DLL eager loading — errors surface at init, not at first use
- Enhanced `Init()` error messages with library path and remediation suggestions
- 85 new null guard test cases

**Impact**: Significantly improved safety and debuggability of GPU backend initialization.

**Links**:
- Upstream release: [go-webgpu v0.4.0](https://github.com/go-webgpu/webgpu/releases/tag/v0.4.0)

---

## [0.7.11] - 2026-02-27

### 🔧 Dependencies Update

Update WebGPU backend to v0.3.2 with crosscall2 callback integration.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.3.1 → **v0.3.2**
- `go-webgpu/goffi` v0.3.9 → **v0.4.0** (indirect)

**Upstream Improvements**:
- crosscall2 integration — callbacks now work from C-library-created threads (Metal, wgpu-native)
- fakecgo trampoline register fixes synced with purego v0.10.0

**Impact**: Improved callback reliability on macOS Metal and native WebGPU implementations.

**Links**:
- Upstream release: [go-webgpu v0.3.2](https://github.com/go-webgpu/webgpu/releases/tag/v0.3.2)

---

## [0.7.10] - 2026-02-18

### 🔧 Dependencies Update

Update WebGPU backend to v0.3.1 with critical ARM64 callback fix.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.3.0 → **v0.3.1**
- `go-webgpu/goffi` v0.3.8 → **v0.3.9** (indirect)

**Upstream Fixes**:
- ARM64 callback trampoline rewrite — fixes LR corruption for callbacks at index > 0
- Symbol rename to prevent linker collision with purego

**Code Quality**:
- Removed 101 unused `//nolint:gosec` directives (gosec linter updated, no longer flags these)
- Standardized remaining nolint comments to short format

**Impact**: Critical fix for macOS Apple Silicon and Linux ARM64 users.

**Links**:
- Upstream release: [go-webgpu v0.3.1](https://github.com/go-webgpu/webgpu/releases/tag/v0.3.1)

---

## [0.7.9] - 2026-02-09

### 🔧 Dependencies Update

Update WebGPU backend to v0.3.0 with new capability-querying API and typed errors.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.2.1 → **v0.3.0**

**New Upstream Features Available**:
- `Surface.GetCapabilities()` — query supported formats, present modes, alpha modes
- `Device.GetFeatures()` / `Device.HasFeature()` — feature enumeration
- `Device.GetLimits()` — device limits (experimental)
- Typed errors with `errors.Is()` / `errors.As()` support (`ErrValidation`, `ErrOutOfMemory`, `ErrInternal`, `ErrDeviceLost`)
- Resource leak detection via `SetDebugMode(true)` / `ReportLeaks()`

**Links**:
- Upstream release: [go-webgpu v0.3.0](https://github.com/go-webgpu/webgpu/releases/tag/v0.3.0)

---

## [0.7.8] - 2026-01-29

### 🔧 GoGPU Ecosystem Integration (Phase 1)

Migrate WebGPU backend to use unified `gputypes` for future dual-backend support.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.1.4 → **v0.2.1**
- `go-webgpu/goffi` v0.3.7 → **v0.3.8**
- `dlclark/regexp2` v1.10.0 → **v1.11.5**
- `google/uuid` v1.3.0 → **v1.6.0**
- Added `gogpu/gputypes` **v0.2.0** (new dependency)

**Changes**:
- Migrated all WebGPU types from `wgpu.*` to `gputypes.*`:
  - `BufferUsage`, `BufferUsageStorage`, `BufferUsageCopySrc`, `BufferUsageCopyDst`
  - `PowerPreferenceHighPerformance`
- Updated 10 files in `internal/backend/webgpu/`
- Fixed 3 prealloc warnings in linter (examples + internal/nn)

**Why This Matters**:
- Prepares codebase for **Pure Go WebGPU backend** (`gogpu/wgpu`)
- Unified type system enables future dual-backend architecture
- Build tags will allow: `go build` (Rust FFI) vs `go build -tags purego` (Pure Go)

**Links**:
- Upstream release: [go-webgpu v0.2.0](https://github.com/go-webgpu/webgpu/releases/tag/v0.2.0)
- GoGPU ecosystem: [github.com/gogpu](https://github.com/gogpu)
- Integration plan: [TASK-110](docs/dev/kanban/backlog/TASK-110-backend-strategy-gogpu.md)

---

## [0.7.7] - 2026-01-06

### 🔧 Public API Improvements

Refactored public API packages to use proper Go interfaces instead of type aliases where possible.

**Improvements**:
- `tensor/`: Added `Backend` interface with 40+ methods (was type alias)
- `nn/`: Added `Module` interface with full method definitions
- `onnx/`: Added `Model` interface for ONNX model operations
- `optim/`: Now uses public `nn.Parameter` in function signatures
- `autodiff/`: Now uses public `tensor` types
- `backend/cpu`, `backend/webgpu`: Added compile-time interface checks

**Technical Details**:
- Improves [pkg.go.dev](https://pkg.go.dev/github.com/born-ml/born) documentation by hiding internal paths
- External packages can now properly import and use the public API
- Some interfaces (`Optimizer`, `ModelReader`) remain as type aliases due to Go's type system constraints

**Fixed Issues**:
- [#25](https://github.com/born-ml/born/issues/25) — ONNX package not accessible from external packages

---

## [0.7.6] - 2026-01-03

### 🔧 ARM64 Darwin Enhancement

Comprehensive ARM64 Darwin support with enhanced struct handling, tested on M3 Pro hardware.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.1.3 → **v0.1.4**
- `go-webgpu/goffi` v0.3.6 → **v0.3.7**

**Improvements**:
- Proper layout for nested and complex struct types
- Automatic struct layout computation for integer/float combinations
- Enhanced struct return handling (9-16 bytes) utilizing X0 and X1 registers

**Fixed Issues**:
- Resolved segmentation fault in string output benchmarks on Darwin systems

**Contributors**:
- @ppoage — ARM64 Darwin implementation, Objective-C test suite, assembly verification

**Links**:
- Upstream release: [go-webgpu v0.1.4](https://github.com/go-webgpu/webgpu/releases/tag/v0.1.4)

---

## [0.7.5] - 2025-12-29

### 🔧 ARM64 Hotfix

Update GPU backend dependencies with critical ARM64 fixes for Apple Silicon.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.1.2 → **v0.1.3**
- `go-webgpu/goffi` v0.3.5 → **v0.3.6**

**Fixed Issues**:
- ARM64 HFA returns (NSRect with 4×float64 now correctly returns all values on Apple Silicon)
- Large struct returns (structs exceeding 16 bytes now properly use X8 register)
- macOS ARM64 display (blank window issue where GPU dimensions returned 0×0)

**Links**:
- Upstream release: [go-webgpu v0.1.3](https://github.com/go-webgpu/webgpu/releases/tag/v0.1.3)

---

## [0.7.4] - 2025-12-27

### ✨ New Feature: Linear Layer Without Bias

Add `WithBias` option to `nn.NewLinear` for creating Linear layers without bias term.

**New API**:
```go
// With bias (default, backwards compatible)
layer := nn.NewLinear(784, 128, backend)

// Without bias (for LLaMA-style models, LM head, etc.)
lmHead := nn.NewLinear(hiddenSize, vocabSize, backend, nn.WithBias(false))
```

**Changes**:
- Add `LinearOption` type and `WithBias(bool)` functional option
- Add `HasBias()` method for introspection
- Update `SwiGLUFFN` to use public API
- Export `WithBias` in public `nn` package

**Use Cases**:
- LM Head in language models (GPT, LLaMA, HRM)
- Attention projections (some architectures)
- SwiGLU FFN layers

**Links**:
- PR: [#22](https://github.com/born-ml/born/pull/22)

---

## [0.7.3] - 2025-12-27

### 🔧 Dependencies Update

Hotfix release updating GPU backend dependencies to latest versions.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.1.1 → **v0.1.2**
- `go-webgpu/goffi` v0.3.3 → **v0.3.5**

**Links**:
- PR: [#21](https://github.com/born-ml/born/pull/21)

---

## [0.7.2] - 2025-12-24

### 🔧 Dependencies Update

Hotfix release updating GPU backend dependencies for improved stability.

**Updated Dependencies**:
- `go-webgpu/webgpu` v0.1.0 → **v0.1.1**
- `go-webgpu/goffi` v0.3.1 → **v0.3.3**

**Documentation**:
- Updated `.claude/CLAUDE.md` to v3.0 (optimized structure, accurate project info)
- Added `TASK-110-backend-strategy-gogpu.md` for future GPU backend strategy planning

**Links**:
- PR: [#18](https://github.com/born-ml/born/pull/18)

---

## [0.7.1] - 2025-12-16

### 🔧 Code Quality Refactoring (Issue #14)

Patch release addressing cognitive complexity concerns raised by community contributor [@marcelloh](https://github.com/marcelloh). Applied [Burn framework](https://github.com/tracel-ai/burn) patterns for improved code quality and maintainability.

**Pre-Slice Bounds Elimination** (`internal/backend/cpu/conv2d.go`, `maxpool2d.go`):
- Extract row slices BEFORE inner loops to eliminate bounds checks
- Hierarchical pre-slicing for nested loop structures
- Enables Go compiler to prove safety and optimize vectorization

**Stride Specialization** (`internal/backend/cpu/conv2d.go`):
- Separate fast paths for `stride=1, padding=0` case (most common)
- Specialized functions: `conv2dFloat32Stride1NoPad`, `conv2dInputBackwardFloat32Stride1NoPad`
- Enables compiler auto-vectorization for common case

**Flash Attention CPU Refactor** (`internal/nn/flash_attention.go`):
- **Complexity reduced: 111 → <30** (removed `//nolint:gocognit` directive)
- Extracted `FlashDims`, `FlashConfig` structs for configuration
- Helper functions: `flashAttentionScoreBlock`, `flashAttentionExtractValues`, `flashAttentionProcessQuery`
- Each helper under 50 AST nodes (Go compiler inlines automatically)

**Autodiff Orchestration** (`internal/autodiff/ops/`):
- Separated orchestration from computation (Burn pattern)
- New files: `conv2d_backward.go`, `maxpool2d_backward.go` in CPU backend
- `autodiff/ops/conv2d.go`: 409 → 67 lines (delegation only)
- Extended Backend interface with backward operation methods

**Parallel Execution Utilities** (`internal/parallel/`):
- New package for reusable parallel execution patterns
- `parallel.Config` - configurable parallelism settings
- `parallel.For()` - parallel for-loop with automatic sequential fallback
- `parallel.ForBatch()` - optimized for batch×channels iteration pattern
- Ready for integration into CPU backend operations

**Backend Interface Extended** (`internal/tensor/backend.go`):
- `Conv2DInputBackward(input, kernel, grad, stride, padding)` - gradient w.r.t. input
- `Conv2DKernelBackward(input, kernel, grad, stride, padding)` - gradient w.r.t. kernel
- `MaxPool2DBackward(input, grad, maxIndices, kernelSize, stride)` - gradient propagation
- WebGPU backend updated with stub implementations

**Code Quality**:
- All files properly formatted (`go fmt ./...`)
- 0 linter issues (golangci-lint)
- All tests passing
- No performance regression

**Files Changed**: 13 files, +994/-460 lines

**Links**:
- Issue: [#14](https://github.com/born-ml/born/issues/14)
- PR: [#15](https://github.com/born-ml/born/pull/15)
- Community: Thanks to [@marcelloh](https://github.com/marcelloh) for the detailed analysis!

---

## [0.7.0] - 2025-12-10

### ⚡ Flash Attention 2 + Speculative Decoding + GGUF Import

Major release focused on inference optimization for LLM deployment.

**Flash Attention 2** (`internal/nn/flash_attention.go`, `internal/nn/online_softmax.go`):
- **O(N) Memory** - Tiled computation never materializes full N×N attention matrix
- **Online Softmax** - Incremental softmax with rescaling for numerical stability
- **WebGPU Shader** - WGSL compute shader with workgroup shared memory
- **Configurable Tiles** - Block sizes 64 and 128 supported
- **Head Dimensions** - Supports 64, 96, 128, 256
- **Causal Masking** - Built-in support for autoregressive models
- **CPU Reference** - Validation implementation for correctness testing
- **2x+ Speedup** - On sequences 8K+ vs standard attention

**Speculative Decoding** (`internal/generate/speculative.go`):
- **Draft Model** - Small model generates K candidate tokens speculatively
- **Parallel Verification** - Target model verifies all candidates in single batch
- **Modified Rejection Sampling** - Mathematically correct token acceptance
- **2-4x Speedup** - For autoregressive text generation
- **Configurable** - Draft steps (K), temperature, sampling parameters

**GGUF Import** (`internal/gguf/`):
- **Parser** - Complete GGUF v3 format parsing (types, metadata, tensor info)
- **Loader** - Memory-mapped tensor data loading
- **K-Quant Dequantization** - Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1
- **Converter** - GGUF tensors to Born tensor format
- **llama.cpp Ecosystem** - Load LLaMA, Mistral, DeepSeek, Qwen models

**Code Quality**:
- Fixed 226 gosec G115 integer overflow warnings across codebase
- All files properly formatted (gofmt)
- 0 linter issues (golangci-lint)

**Tests**:
- Flash Attention: GPU vs CPU correctness validation (< 1e-4 error)
- Speculative Decoding: 11 tests, 93.1% coverage
- GGUF: 52 tests, 75% coverage

**Files Added**:
- `internal/nn/flash_attention.go` - Flash Attention module
- `internal/nn/online_softmax.go` - Online softmax implementation
- `internal/nn/flash_attention_test.go` - CPU tests
- `internal/nn/flash_attention_gpu_test.go` - GPU tests
- `internal/backend/webgpu/flash_attention.go` - GPU execution
- `internal/backend/webgpu/shaders.go` - Added flashAttentionShader
- `internal/generate/speculative.go` - Speculative decoding
- `internal/generate/speculative_test.go` - Speculative tests
- `internal/gguf/` - Complete GGUF package (types, parser, loader, dequant, convert)

---

## [0.6.0] - 2025-12-04

### 🚀 ONNX Import & Lazy GPU Mode

Major release adding ONNX model import and GPU-resident lazy evaluation for dramatically improved performance.

**ONNX Import API** (`internal/onnx/`):
- **ONNX Parser** - Parse `.onnx` model files (protobuf format)
- **Model Loader** - Load weights and construct computation graph
- **30+ Operators** - Standard ONNX operator support:
  - Activations: ReLU, Sigmoid, Tanh, Softmax, GELU, LeakyReLU
  - Math: MatMul, Add, Mul, Div, Sub, Sqrt, Pow, Exp, Log
  - Shape: Reshape, Transpose, Squeeze, Unsqueeze, Concat, Split
  - Utility: Gather, Slice, Cast, Constant, Identity, Flatten
- **Operator Registry** - Extensible operator registration system

**Lazy GPU Evaluation** (`internal/tensor/lazy_gpu.go`):
- **GPU-Resident Tensors** - Data stays on GPU until explicitly needed
- **LazyGPUData** - Reference to GPU buffer with lazy CPU transfer
- **Automatic Memory Management** - `runtime.SetFinalizer` for GPU buffer cleanup
- **Zero CPU Round-trips** - Chained operations stay entirely on GPU

**Command Batching** (`internal/backend/webgpu/`):
- **Batch GPU Commands** - Accumulate commands instead of immediate submit
- **Reduced Sync Overhead** - ~200 submits → 1-2 per operation chain
- **FlushCommands()** - Explicit synchronization when needed
- **Performance Impact**: ~90s/step → <5s/step for model training

**GPU-to-GPU Copy**:
- **CopyBufferToBuffer** - Direct GPU memory transfer
- **No CPU Round-trip** - Eliminated GPU→CPU→GPU transfers in lazy chains
- **~100x Speedup** - Per-operation transfer overhead eliminated

**Raw Tensor Operations** (`internal/tensor/raw_ops.go`):
- **50+ Operations** - Comprehensive tensor manipulation
- **Argmax, TopK** - Selection operations
- **Type Conversions** - Float32, Int32, Bool conversions
- **Broadcasting** - NumPy-style shape broadcasting
- **Advanced Indexing** - Gather, Scatter operations

**Bug Fixes**:
- Fixed GPU memory leak when lazy tensors go out of scope
- Fixed typed accessors (AsInt32, AsInt64, etc.) bypassing lazy realization
- Fixed Where and Sum operations missing lazy mode support

**Tests**:
- 15+ new ONNX tests (parser, loader, operators)
- Lazy mode chain tests
- Command batching tests

**Files Added**:
- `internal/onnx/` - Complete ONNX import package
- `internal/tensor/lazy_gpu.go` - Lazy GPU data structures
- `internal/tensor/raw_ops.go` - Raw tensor operations
- `internal/backend/webgpu/lazy_compute.go` - Lazy GPU operations
- `internal/backend/webgpu/gpu_*.go` - GPU tensor and autodiff support

---

## [0.5.5] - 2025-12-03

### ⚡ WebGPU Performance Hotfix

Critical performance fix for transformer training on WebGPU backend.

**Problem Fixed**:
- Multi-dimensional Transpose operations (3D+) were falling back to CPU
- Expand (broadcasting) was CPU-only
- Result: ~60s/batch for small transformer models (should be <1s)

**New GPU Operations**:
- **TransposeND shader** - N-dimensional transpose on GPU (up to 6D)
- **Expand shader** - NumPy-style broadcasting on GPU
- Both support `float32` and `int32` data types

**Performance Impact**:
- ~60x speedup for attention operations
- Transformer training now usable on WebGPU

**Tests**:
- 9 new tests: `TestTranspose3D`, `TestTranspose4D`, `TestTranspose5D`, `TestExpandBroadcast`, etc.

**Files Changed**:
- `internal/backend/webgpu/shaders.go` - Added WGSL shaders
- `internal/backend/webgpu/compute.go` - Added `runTransposeND`, `runExpand`
- `internal/backend/webgpu/ops.go` - Removed CPU fallback
- `internal/backend/webgpu/ops_extended.go` - Removed CPU fallback
- `internal/backend/webgpu/ops_nd_test.go` - New test file

## [0.5.4] - 2025-12-03

### 💾 Model Serialization

Production-ready model serialization with Format v2 best practices.

**New Features**:
- **Born Native Format v2** (`.born`) - SHA-256 checksum, security validation
- **Checkpoint API** - Save/resume training with optimizer state
- **SafeTensors Export** - HuggingFace ecosystem compatibility
- **Memory-Mapped Reader** - Efficient loading for 70GB+ models

**API**:
- `nn.Save(model, "model.born", "ModelType", metadata)` - Save model
- `nn.Load("model.born", backend, model)` - Load model
- `nn.SaveCheckpoint(path, model, optimizer, epoch, step, loss)` - Save checkpoint
- `nn.LoadCheckpoint(path, backend, model, optimizer)` - Resume training
- `serialization.WriteSafeTensors(path, tensors, metadata)` - Export for HuggingFace

**New Package**:
- `internal/serialization` - Format writer/reader, validation, mmap

**Tests**:
- 26 new tests for serialization, checkpoints, SafeTensors

## [0.5.3] - 2025-12-02

### 🐛 WebGPU Backend Fixes (HRM Compatibility)

**Bug Fixes**:
- **Comparison ops** - Now always return `float32` (0.0/1.0), even for `int32` inputs
- **Sum int32** - Added WGSL shader for int32 sum reduction
- **Sum scalar shape** - Fixed return shape from `[1]` to `[]` for proper scalar handling
- **Where int32 condition** - Added support for int32 condition tensors
- **Where broadcasting** - Added NumPy-style broadcasting (like Burn)
- **Gather backward** - Support for int32, int64, float32 index tensors

**New Functions**:
- `runComparisonOp` - Dedicated function for comparison operations
- `int32ToFloat32` - Helper for int32 to float32 conversion

**Tests**:
- 3 new Gather backward tests (int64 indices, boundary, dim0 2D)

## [0.5.2] - 2025-12-01

### ✨ Public WebGPU API

- Added public `backend/webgpu` package with `NewBackend()` function
- Windows build tag support for WebGPU
- Updated README with WebGPU API example

## [0.5.1] - 2025-12-01

### 🐛 Fixes

- Minor fixes after v0.5.0 release

## [0.5.0] - 2025-12-01

### 🚀 Phase 5: LLM Support

Major release adding complete LLM inference support! Run LLaMA, Mistral, DeepSeek, and other modern language models with Born.

### ✨ Added

**Grouped Query Attention (GQA)** (`internal/nn/gqa.go`):
- **GroupedQueryAttention** - Memory-efficient attention for LLaMA 2/3, Mistral
- **RepeatKV** - KV head broadcasting (e.g., 8 KV heads → 32 Q heads)
- **MQA helper** - Multi-Query Attention config (extreme GQA with 1 KV head)
- Full RoPE integration with KV-cache support
- 4:1 memory savings for KV-cache vs standard MHA

**SwiGLU & GLU Variants** (`internal/nn/glu.go`, `internal/nn/swiglu_ffn.go`):
- **SwiGLU** - `x * SiLU(gate)` activation (LLaMA, Mistral)
- **GeGLU** - `x * GELU(gate)` activation
- **ReGLU** - `x * ReLU(gate)` activation
- **GLU** - `x * sigmoid(gate)` (classic)
- **SwiGLUFFN** - Complete feed-forward module with gate/up/down projections
- Configurable bias (LLaMA uses no bias)

**Model Loader** (`internal/loader/`):
- **GGUF format support** - Read LLaMA, Mistral, DeepSeek model files
- **GGUFReader** - Parse metadata and tensor info
- **Weight Mappers** - Architecture-specific weight name translation
  - `LLaMAMapper` - LLaMA 1/2/3 models
  - `MistralMapper` - Mistral 7B and variants
  - `DeepSeekMapper` - DeepSeek models
- **DetectArchitecture** - Auto-detect model type from tensor names
- Support for F32, F16 dtypes (quantized types require dequant)

**Tokenizer Integration** (`internal/tokenizer/`):
- **TikToken** - OpenAI's BPE tokenizer (GPT-3.5, GPT-4)
- **BPE Tokenizer** - Generic Byte Pair Encoding
- **HuggingFace format** - Load tokenizer.json from HF models
- **Chat Templates** - Format multi-turn conversations
  - ChatML (OpenAI style)
  - LLaMA (Meta format)
  - Mistral (with [INST] tags)
- **Special tokens** - BOS, EOS, PAD, UNK handling
- **AutoLoad** - Auto-detect tokenizer type from path

**Sampling Strategies** (`internal/generate/sampling.go`):
- **Temperature** - Control randomness (0 = greedy)
- **Top-K** - Sample from top K tokens
- **Top-P (nucleus)** - Sample from smallest set with P cumulative probability
- **Min-P** - Filter tokens below P * max_prob threshold
- **Repetition Penalty** - Penalize repeated tokens
- **Frequency Penalty** - Penalize based on token frequency
- **Presence Penalty** - Penalize based on token presence
- **Configurable seed** - Reproducible sampling

**Text Generation** (`internal/generate/generator.go`):
- **TextGenerator** - High-level API for text generation
- **Streaming API** - Token-by-token generation with channels
- **Chat API** - Multi-turn conversation with templates
- **GenerateConfig** - Max tokens, min tokens, stop strings/tokens
- **GenerateResult** - Token, token ID, done flag, reason
- **KV-cache integration** - Efficient autoregressive generation
- **Echo prompt** - Optionally include prompt in output

**Multi-Output Autodiff** (`internal/autodiff/ops/`):
- **MultiOutputOperation** - Interface for ops with multiple outputs
- **BackwardMulti** - Compute gradients for multi-output ops
- **ChunkOp** - Fixed backward pass for tensor chunking
- **GatherOp** - Scatter-add gradient computation

**Public API** (`nn/`, `generate/`, `tokenizer/`, `loader/`):
- Complete public wrappers for all new types
- Type aliases for seamless internal/public integration
- Documentation with examples

### 📊 Testing

- **100+ new unit tests** across all LLM modules
- **Comprehensive sampling tests** - All strategies validated
- **Generator tests** - Streaming, stop conditions, chat
- **Tokenizer tests** - Encode/decode roundtrip, special tokens
- **0 golangci-lint issues**

### 🧪 Test Coverage

| Package | Tests | Status |
|---------|-------|--------|
| internal/nn (GQA, SwiGLU) | 35+ | ✅ |
| internal/tokenizer | 27 | ✅ |
| internal/generate | 17 | ✅ |
| internal/loader | 10+ | ✅ |
| internal/autodiff/ops | 20+ | ✅ |

### 🎯 What You Can Build Now

```go
import (
    "github.com/born-ml/born/generate"
    "github.com/born-ml/born/tokenizer"
    "github.com/born-ml/born/loader"
)

// Load tokenizer
tok, _ := tokenizer.NewTikTokenForModel("gpt-4")

// Load model
model, _ := loader.OpenModel("llama-7b.gguf")

// Create generator
gen := generate.NewTextGenerator(model, tok, generate.SamplingConfig{
    Temperature: 0.7,
    TopP:        0.9,
    TopK:        40,
})

// Generate text
result, _ := gen.Generate("Hello!", generate.GenerateConfig{MaxTokens: 100})

// Or stream tokens
stream, _ := gen.GenerateStream("Once upon", generate.GenerateConfig{MaxTokens: 50})
for chunk := range stream {
    fmt.Print(chunk.Token)
}

// Chat with templates
messages := []tokenizer.ChatMessage{
    {Role: "user", Content: "What is 2+2?"},
}
response, _ := gen.Chat(messages, tokenizer.NewChatMLTemplate(), config)
```

### 📈 Performance

| Feature | Benchmark |
|---------|-----------|
| GQA 32Q/8KV | 4x KV-cache memory savings |
| SwiGLU FFN | 2.7x expansion (vs 4x standard) |
| TikToken | ~1M tokens/sec encoding |
| Top-P sampling | O(n log n) sorting |

---

## [0.4.0] - 2025-12-01

### 🚀 Phase 4: Attention Mechanisms

Major release adding complete transformer architecture support! Build GPT, LLaMA, BERT, and modern LLM architectures with Born.

### ✨ Added

**Attention Mechanisms** (`internal/nn/`):
- **Scaled Dot-Product Attention (SDPA)** - Core attention with optional mask and dropout
- **Multi-Head Attention (MHA)** - Full implementation with WQ, WK, WV, WO projections
- **KV-Cache** - Efficient autoregressive generation (3.94x speedup for 100 tokens)

**Normalization Layers** (`internal/nn/`):
- **LayerNorm** - Classic layer normalization with learnable gamma/beta
- **RMSNorm** - Root Mean Square normalization (LLaMA style)

**Positional Encodings** (`internal/nn/`):
- **RoPE (Rotary Position Embedding)** - Used by LLaMA, Mistral, DeepSeek
- **ALiBi (Attention with Linear Biases)** - Used by BLOOM, MPT
- **Sinusoidal** - Original Transformer positional encoding
- **Learned** - Trainable position embeddings (GPT-2 style)

**Transformer Building Blocks** (`internal/nn/`):
- **TransformerBlock** - Complete transformer layer with:
  - Pre-Norm (LLaMA style) and Post-Norm (original) support
  - RMSNorm or LayerNorm selection
  - Configurable attention and FFN dimensions
- **FFN (Feed-Forward Network)** - SiLU activation (LLaMA style)
- **ForwardWithCache** - Efficient inference with KV-cache

**Tensor Operations** (`internal/tensor/`, `internal/backend/cpu/`):
- **BatchMatMul** - Native 3D/4D batched matrix multiplication
  - `[B, M, K] @ [B, K, N] → [B, M, N]` (3D)
  - `[B, H, M, K] @ [B, H, K, N] → [B, H, M, N]` (4D)
- Refactored SDPA to use BatchMatMul (-40% code)

### 🔧 Fixed

- **Scalar gradient broadcasting** - Fixed `reduceBroadcast` panic when propagating scalar gradients
- **Multi-dim Softmax backward** - Now supports 3D/4D tensors (not just 2D)

### 📊 Testing

- **70+ new unit tests** across attention modules
- **Comprehensive benchmarks** for all new components
- **0 golangci-lint issues**
- KV-Cache: 3.94x speedup verified
- Parameter counts verified (7.1M per transformer block, matching GPT-2)

### 🎯 What You Can Build Now

```go
import (
    "github.com/born-ml/born/nn"
    "github.com/born-ml/born/tensor"
)

// Create a transformer block (GPT-2 style)
config := nn.TransformerConfig{
    EmbedDim:   768,
    NumHeads:   12,
    FFNDim:     3072,
    NormFirst:  true,   // Pre-Norm (LLaMA)
    UseRMSNorm: true,   // RMSNorm (LLaMA)
    NormEps:    1e-5,
}
block := nn.NewTransformerBlock(config, backend)

// Forward pass
x := tensor.Randn[float32](tensor.Shape{1, 512, 768}, backend)
output := block.Forward(x, nil)

// With KV-Cache for generation
cache := nn.NewKVCache(1, 12, 2048, 64, backend)
for i := 0; i < 100; i++ {
    token := getNextToken()
    output := block.ForwardWithCache(token, cache)
}
```

### 📈 Performance

| Operation | Benchmark |
|-----------|-----------|
| SDPA (512 seq) | 89.2% coverage |
| MHA (768d/12h) | 2.3M params verified |
| KV-Cache (100 tokens) | **3.94x speedup** |
| TransformerBlock | ~7.1M params/block |
| RoPE (2048 seq) | Pre-computed cos/sin |

---

## [0.3.0] - 2025-11-30

### 🚀 Phase 2.5: Transformer Primitives + Public API

Major release adding essential operations for modern transformer architectures (LLaMA, Mistral, GPT), the HRM Model, and **31 type-safe public API operations**!

### ✨ Added

**Math Operations** (`internal/backend/cpu/math.go`, `internal/autodiff/ops/`):
- `Exp()` - Exponential function with gradient support
- `Sqrt()` - Square root with stable gradients
- `Rsqrt()` - Reciprocal square root (1/√x) for normalization layers
- `Cos()` - Cosine for RoPE (Rotary Position Embedding)
- `Sin()` - Sine for RoPE implementations

**Reduction Operations** (`internal/backend/cpu/reduce.go`):
- `SumDim(dim, keepDim)` - Sum along dimension with optional keepDim
- `MeanDim(dim, keepDim)` - Mean along dimension with optional keepDim
- Supports negative dimensions (-1 for last dimension)
- Broadcasting-aware for gradient computation

**Tensor Manipulation** (`internal/backend/cpu/manipulation.go`):
- `Cat(tensors, dim)` - Concatenate tensors along dimension
- `Chunk(n, dim)` - Split tensor into n equal chunks
- `Unsqueeze(dim)` - Add dimension of size 1
- `Squeeze(dim)` - Remove dimensions of size 1

**Indexing Operations** (`internal/backend/cpu/indexing.go`):
- `Gather(dim, index)` - Select elements using index tensor
- `Where(condition, x, y)` - Conditional element selection

**Neural Network Layers** (`internal/nn/`):
- **SiLU (Swish)** activation: `x * sigmoid(x)` with autodiff
- **RMSNorm** layer: Root Mean Square Normalization with learnable gamma
- **Embedding** layer: Token lookup table for NLP models

**Gradient Control** (`internal/autodiff/`):
- `NoGrad(func)` - Context manager to disable gradient recording (inference mode)
- `Detach()` - Break gradient chain while keeping tensor values

**Public API Operations** (`internal/tensor/ops_extended.go`, `tensor/`):

31 type-safe operations now available via `github.com/born-ml/born/tensor`:

- **Scalar (4)**: `MulScalar`, `AddScalar`, `SubScalar`, `DivScalar`
- **Math (6)**: `Log`, `Exp`, `Sqrt`, `Rsqrt`, `Cos`, `Sin`
- **Activation (1)**: `Softmax(dim)`
- **Comparison (12)**: `Greater`/`Gt`, `Lower`/`Lt`, `GreaterEqual`/`Ge`, `LowerEqual`/`Le`, `Equal`/`Eq`, `NotEqual`/`Ne`
- **Boolean (3)**: `Or`, `And`, `Not`
- **Reduction (2)**: `Sum`, `Argmax`
- **Type Conversion (6)**: `Int32`, `Int64`, `Float32`, `Float64`, `Uint8`, `Bool`
- **Shape (1)**: `Expand`

Example usage:
```go
import "github.com/born-ml/born/tensor"

x := tensor.Randn[float32](tensor.Shape{2, 3}, backend)
y := x.MulScalar(2.0)           // Scalar operations
mask := x.Greater(y)            // Comparison (returns Tensor[bool, B])
z := x.Softmax(-1)              // Activation
total := x.Sum()                // Reduction
i := x.Int32()                  // Type conversion
```

### 📊 Testing

- **112 new unit tests** added across all features
- **0 golangci-lint issues** (maintained strict quality standards)
- All autodiff operations validated with numerical gradient checking
- Comprehensive edge case coverage (negative dims, broadcasting, etc.)

### 🧪 Test Coverage

| Package | Coverage | Tests |
|---------|----------|-------|
| backend/cpu (math) | 79.0% | 23 |
| backend/cpu (reduce) | 80.2% | 17 |
| backend/cpu (manipulation) | - | 29 |
| backend/cpu (indexing) | - | 11 |
| autodiff/ops | 69.6% | - |
| nn (SiLU, RMSNorm, Embedding) | - | 18 |
| **Total Phase 2.5** | - | **112** |

### 🔧 Changed

- Updated `tensor.Backend` interface with new operations
- Extended `.golangci.yml` with exclusions for intentional patterns
- WebGPU backend stubs added for all new operations (CPU-only for now)

### 📦 New Files

```
internal/backend/cpu/
├── math.go              # Exp, Sqrt, Rsqrt, Cos, Sin
├── math_test.go         # 23 tests
├── reduce.go            # SumDim, MeanDim
├── reduce_test.go       # 17 tests
├── manipulation.go      # Cat, Chunk, Unsqueeze, Squeeze
├── indexing.go          # Gather, Where
└── indexing_test.go     # 11 tests

internal/autodiff/ops/
├── exp.go, sqrt.go, rsqrt.go, cos.go, sin.go
├── sumdim.go, meandim.go
├── silu.go
├── embedding.go
├── math_test.go
├── reduce_test.go
└── silu_test.go

internal/nn/
├── rmsnorm.go           # RMSNorm layer
├── rmsnorm_test.go      # 8 tests
├── embedding.go         # Embedding layer
├── embedding_test.go    # 8 tests
└── activation.go        # Added SiLU

internal/tensor/
└── ops_extended.go      # 31 public API wrappers (470 lines)

internal/backend/cpu/
├── scalar.go            # MulScalar, AddScalar, SubScalar, DivScalar
├── activation.go        # Softmax (n-dimensional, numerically stable)
├── comparison.go        # Greater, Lower, Equal, etc.
├── boolean.go           # Or, And, Not
├── conversion.go        # Cast for all dtype pairs
└── shape.go             # Expand with broadcasting

internal/backend/webgpu/
└── ops_extended.go      # Stubs + working Softmax
```

### 🎯 What This Enables

With Phase 2.5 primitives, Born can now support:

**Transformer Components:**
- ✅ **RoPE** (Rotary Position Embedding) - built from `Cos`, `Sin`, `Cat`
- ✅ **SwiGLU** activation - built from `Linear`, `SiLU`, `Chunk`
- ✅ **RMSNorm** - directly available as layer
- ✅ **Stablemax** (HRM) - built from `Where`, `SumDim`, `Gather`

**Modern LLM Architectures:**
- ✅ LLaMA (Meta)
- ✅ Mistral AI models
- ✅ GPT-style transformers
- ✅ **HRM** (Hierarchical Reasoning Model)

**Inference Capabilities:**
- ✅ Token embedding lookup
- ✅ Position encoding (RoPE)
- ✅ Layer normalization (RMSNorm)
- ✅ Modern activations (SiLU/Swish)
- ✅ Gradient control for inference (`NoGrad`, `Detach`)

### 🚀 Coming in v0.4.0

- Multi-head attention (MHA) layer
- Layer normalization variants
- More positional encodings (Absolute, Learned)
- KV-cache for efficient inference
- Linux/macOS WebGPU support

---

## [0.2.0] - 2025-11-28

### 🚀 Phase 2: WebGPU GPU Backend

Major release introducing GPU acceleration via WebGPU - the first production-ready Go ML framework with zero-CGO GPU support!

### ✨ Added

**WebGPU Backend** (`internal/backend/webgpu/`):
- **Zero-CGO GPU acceleration** via [go-webgpu](https://github.com/AlfredDobra662/webgpu) v0.1.0
- **WGSL compute shaders** for all tensor operations
- **Buffer pool** with size-based categorization for memory efficiency
- **Memory statistics** tracking (allocations, peak usage, pool hits/misses)
- **Graceful degradation** when wgpu_native.dll not available (panic recovery)

**GPU Operations**:
- Element-wise: `Add`, `Sub`, `Mul`, `Div`
- Matrix: `MatMul` (tiled algorithm, 16x16 workgroups)
- Shape: `Reshape`, `Transpose`
- Activations: `ReLU`, `Sigmoid`, `Tanh`, `Softmax`

**CPU Backend Enhancements**:
- `Softmax` operation added
- Backend now implements full `tensor.Backend` interface

**Examples**:
- `examples/mnist-gpu/` - CPU vs WebGPU benchmark (~123x MatMul speedup)

**Documentation**:
- `docs/PHILOSOPHY.md` - Framework philosophy and design principles
- `docs/USE_CASES.md` - Real-world use cases and deployment scenarios
- Updated README with performance benchmarks

### 📊 Performance

**Benchmarks** (NVIDIA RTX GPU vs CPU):

| Operation | Size | CPU | WebGPU | Speedup |
|-----------|------|-----|--------|---------|
| MatMul | 1024×1024 | 847ms | 6.9ms | **123x** |
| MatMul | 512×512 | 105ms | 2.1ms | **50x** |
| MatMul | 256×256 | 13ms | 1.3ms | **10x** |
| Add | 1M elements | 1.2ms | 0.15ms | **8x** |

**MNIST MLP Inference** (batch=256):
- CPU: ~45ms/batch
- WebGPU: ~4.1ms/batch
- **Speedup: 10.9x**

### 🔧 Changed

- Build tags added for Windows-only WebGPU code (`//go:build windows`)
- `go.sum` now committed (was incorrectly in .gitignore)
- Updated all documentation for v0.2.0 milestone

### 🧪 Testing

- **13 new WebGPU operation tests** (ops_test.go)
- **7 buffer pool tests** (buffer_pool_test.go)
- **26 benchmark functions** for CPU vs GPU comparison
- All tests pass on Ubuntu, macOS, Windows
- WebGPU tests skip gracefully on systems without GPU support

### 📦 New Files

```
internal/backend/webgpu/
├── backend.go          # WebGPU backend initialization
├── ops.go              # Operation implementations
├── compute.go          # Compute pipeline management
├── shaders.go          # WGSL shader sources
├── buffer_pool.go      # GPU buffer pooling
├── *_test.go           # Tests and benchmarks
examples/mnist-gpu/
└── main.go             # GPU benchmark example
docs/
├── PHILOSOPHY.md       # Framework philosophy
└── USE_CASES.md        # Use cases
```

### ⚠️ Platform Support

- **Windows**: Full WebGPU support (requires wgpu_native.dll)
- **Linux/macOS**: CPU backend only (WebGPU builds skipped)
- WebGPU on Linux/macOS planned for future release

### 🚀 Coming in v0.3.0

- BatchNorm2D for training stability
- Dropout for regularization
- Model serialization (save/load)
- Linux WebGPU support via Vulkan
- ONNX model import

---

## [0.1.1] - 2025-11-17

### 🔥 Critical Hotfix

**BREAKING (but necessary)**: v0.1.0 had no usable public API! All packages were in `internal/` which cannot be imported by external projects. This hotfix adds proper public packages.

### ✨ Added

**Public API Packages**:
- `github.com/born-ml/born/tensor` - Type-safe tensor operations
- `github.com/born-ml/born/nn` - Neural network modules (Linear, Conv2D, MaxPool2D, etc.)
- `github.com/born-ml/born/optim` - Optimizers (SGD, Adam)
- `github.com/born-ml/born/backend/cpu` - CPU backend
- `github.com/born-ml/born/autodiff` - Automatic differentiation

**Documentation**:
- Comprehensive package documentation for pkg.go.dev
- Usage examples in each package
- API reference comments on all public types/functions

### 🔧 Changed

- Updated examples to use public API
- README updated with correct import paths

### 📦 Migration from v0.1.0

**Before (v0.1.0 - broken for external use)**:
```go
import "github.com/born-ml/born/internal/tensor"  // ❌ Cannot import!
```

**After (v0.1.1 - works!)**:
```go
import "github.com/born-ml/born/tensor"  // ✅ Public API
```

### 🧪 Testing

- All tests pass (internal tests unchanged)
- golangci-lint: 0 issues
- Public packages compile successfully
- Examples work with new imports

### 📊 Statistics

- +876 lines of public API code
- 9 new public files (doc.go + package wrappers)
- 5 public packages created

---

## [0.1.0] - 2025-11-17

### 🎉 Initial Release

First public release of Born ML Framework - a modern, type-safe machine learning framework for Go.

*Released in celebration of Go's 16th anniversary (November 10, 2009 - 2025)* 🎂

### ✨ Features

#### Core Framework
- **Tensor API** with generic type safety (`Tensor[T, B]`)
- **Shape validation** with NumPy-style broadcasting
- **Zero-copy operations** where possible
- **Device abstraction** (CPU, with GPU planned)

#### Automatic Differentiation
- **Tape-based reverse-mode autodiff**
- **Decorator pattern** (wraps any backend with autodiff)
- **Gradient tape** with operation recording
- **Backward pass** with efficient chain rule

#### Neural Network Modules
- **Linear** layers with Xavier initialization
- **Conv2D** (2D convolution) with im2col algorithm
- **MaxPool2D** (2D max pooling)
- **Activation functions**: ReLU, Sigmoid, Tanh
- **Loss functions**: CrossEntropyLoss with numerical stability
- **Parameter management** for optimization

#### Optimizers
- **SGD** with momentum
- **Adam** with bias correction

#### Backend
- **CPU Backend** with optimized implementations
- Im2col algorithm for efficient convolutions
- Float32 and Float64 support
- Batch processing

### 📊 Validated Performance

**MNIST Classification**:
- MLP (2-layer): **97.44%** accuracy (101,770 parameters)
- CNN (LeNet-5): **98.18%** accuracy (44,426 parameters)

### 📚 Examples

- **MNIST MLP** - Fully connected network example
- **MNIST CNN** - Convolutional neural network example (LeNet-5 style)

### 🧪 Testing

- **33 new tests** for Conv2D and MaxPool2D
- **Numerical gradient verification** for all autodiff operations
- **Integration tests** for end-to-end workflows
- **Overall test coverage**: 53.7%

### 🏗️ Architecture

**Zero External Dependencies** (core framework):
- Pure Go implementation
- Standard library only
- Type-safe generics (Go 1.25+)

### 📖 Documentation

- Comprehensive README with quickstart
- Example code with detailed comments
- API documentation in code

### 🔧 Technical Highlights

1. **ReshapeOp** - Enables gradient flow through reshape operations (critical for Conv2D bias)
2. **TransposeOp** - Proper gradient propagation for matrix transposes
3. **Im2col Algorithm** - Efficient convolution via matrix multiplication
4. **Max Index Tracking** - For MaxPool2D gradient routing
5. **Xavier Initialization** - For stable training

### ⚠️ Known Limitations

- CPU-only (GPU support planned for v0.2.0)
- No model save/load yet
- Limited data augmentation
- No distributed training

### 🚀 Coming in v0.2.0

- BatchNorm2D for training stability
- Dropout for regularization
- Model serialization
- Data augmentation
- GPU backend (CUDA)

---

## Release Notes

### Breaking Changes
None (initial release)

### Migration Guide
N/A (initial release)

### Contributors
- Claude Code AI Assistant
- Born ML Project Team

---

[0.7.10]: https://github.com/born-ml/born/releases/tag/v0.7.10
[0.7.9]: https://github.com/born-ml/born/releases/tag/v0.7.9
[0.7.8]: https://github.com/born-ml/born/releases/tag/v0.7.8
[0.7.15]: https://github.com/born-ml/born/releases/tag/v0.7.15
[0.7.14]: https://github.com/born-ml/born/releases/tag/v0.7.14
[0.7.13]: https://github.com/born-ml/born/releases/tag/v0.7.13
[0.7.12]: https://github.com/born-ml/born/releases/tag/v0.7.12
[0.7.11]: https://github.com/born-ml/born/releases/tag/v0.7.11
[0.7.10]: https://github.com/born-ml/born/releases/tag/v0.7.10
[0.7.9]: https://github.com/born-ml/born/releases/tag/v0.7.9
[0.7.8]: https://github.com/born-ml/born/releases/tag/v0.7.8
[0.7.7]: https://github.com/born-ml/born/releases/tag/v0.7.7
[0.7.6]: https://github.com/born-ml/born/releases/tag/v0.7.6
[0.7.5]: https://github.com/born-ml/born/releases/tag/v0.7.5
[0.7.4]: https://github.com/born-ml/born/releases/tag/v0.7.4
[0.7.3]: https://github.com/born-ml/born/releases/tag/v0.7.3
[0.7.2]: https://github.com/born-ml/born/releases/tag/v0.7.2
[0.7.1]: https://github.com/born-ml/born/releases/tag/v0.7.1
[0.7.0]: https://github.com/born-ml/born/releases/tag/v0.7.0
[0.6.0]: https://github.com/born-ml/born/releases/tag/v0.6.0
[0.5.5]: https://github.com/born-ml/born/releases/tag/v0.5.5
[0.5.4]: https://github.com/born-ml/born/releases/tag/v0.5.4
[0.5.3]: https://github.com/born-ml/born/releases/tag/v0.5.3
[0.5.2]: https://github.com/born-ml/born/releases/tag/v0.5.2
[0.5.1]: https://github.com/born-ml/born/releases/tag/v0.5.1
[0.5.0]: https://github.com/born-ml/born/releases/tag/v0.5.0
[0.4.0]: https://github.com/born-ml/born/releases/tag/v0.4.0
[0.3.0]: https://github.com/born-ml/born/releases/tag/v0.3.0
[0.2.0]: https://github.com/born-ml/born/releases/tag/v0.2.0
[0.1.1]: https://github.com/born-ml/born/releases/tag/v0.1.1
[0.1.0]: https://github.com/born-ml/born/releases/tag/v0.1.0
