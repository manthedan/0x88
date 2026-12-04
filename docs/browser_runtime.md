# Browser Runtime Plan

For the canonical cross-engine Runtime Configuration, benchmark artifact, and footprint schemas, see [Browser Runtime Configuration and Benchmark Schema](browser_runtime_configuration_and_benchmark_schema.md).

The shared engine substrate is backend-neutral:

1. chess rules and move encoding live in `src/chess/`;
2. feature encoding and `Evaluator` live in `src/nn/`;
3. search consumes only `BoardState` plus an `Evaluator`.

Research lanes may add:

- ONNX Runtime Web WASM evaluator;
- WebGPU/FP16 evaluator;
- worker message protocol and model cache;
- progressive loading from micro to balanced model.

Those lanes must not change move encoding or feature fixtures without a new benchmark id.

## Cross-origin isolation / serious browser mode

Threaded WASM requires `SharedArrayBuffer`, which browsers only expose when the page is cross-origin isolated. Local/dev/preview servers should send:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

This permits threaded CPU paths:

- threaded Stockfish WASM (`sfFlavor=lite-threaded` or `sfFlavor=threaded`, optionally `sfThreads=N`);
- threaded ORT WASM CPU inference (`ortThreads=auto` or `ortThreads=N`).

Stockfish defaults to lite single-thread. ORT defaults depend on context:
main-thread and Node sessions use one thread; dev workers leave ORT's default;
isolated built CPU-only workers auto-thread (at most four and half the logical
cores). Built GPU-capable workers stay at one, including `ortThreads=auto`.
Explicit integer overrides are available for controlled experiments. The arena
runtime badge reports isolation, `SharedArrayBuffer`, WebGPU, ORT provider/threads
and threaded Stockfish availability.

Vite dev/preview is configured with the isolation headers. For static built assets, use:

```sh
npm run build:client
npm run web:isolated:static
```

Stockfish assets are staged under `public/stockfish/` from the pinned package
and maintained custom builds. ORT stages three matched glue/binary pairs under
`/ort/`: GPU-capable Asyncify and JSPI, plus plain CPU-only WASM. JSPI is the
production GPU choice when supported; Asyncify is the GPU fallback and Node's
inlined-glue match. A thread committed to the CPU-only pair cannot later use
WebGPU. Each glue supplies its own pthread bootstrap. See
[`engine_integration_architecture.md`](./engine_integration_architecture.md#onnx-runtime-packaging)
for the six-file allowlist and locked-artifact rules.

## Runtime audit and browser smoke validation

Runtime audit events are intentionally browser-visible and machine-readable. 0x88 emits `console.info('[lc0-browser-runtime-audit]', detail)` plus the `lc0-browser-runtime-audit` `window` event. Payload fields distinguish model identity (`family`, `modelId`, `modelUrl`, `metaUrl`) from runtime configuration (`requestedRuntime`, `resolvedRuntime`, `runtimeConfigId`, `manifestUrl`, `fallbackReason`, `searchBudget`). The LC0 audit panels filter to `family === 'lc0'`; Centipawn audit events remain available in the browser event stream without overwriting LC0 runtime details.

For built-client smoke checks, run:

```sh
npm run dist:browser-smoke
npm run engines:integrity-smoke
```

Current policy: ORT-Web is the production neural inference runtime.
