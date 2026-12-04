# 0x88 docs map

This directory holds durable browser-product, runtime, porting, distribution,
provenance, and license documentation.

Every tracked Markdown file under `docs/` is linked from this index;
`tests/docs_index.test.mjs` fails otherwise.

## Product and runtime

- [`engine_catalog.md`](engine_catalog.md) — browser engine families and variant cards.
- [`engine_integration_architecture.md`](engine_integration_architecture.md) — end-to-end engine onboarding architecture.
- [`browser_runtime.md`](browser_runtime.md) — current runtime/context guide.
- [`browser_uci_adapter_contract.md`](browser_uci_adapter_contract.md) — browser UCI adapter contract.
- [`neural_browser_runtimes.md`](neural_browser_runtimes.md) — browser neural inference runtime overview.
- [`cpu_wasm_runtimes.md`](cpu_wasm_runtimes.md) — CPU WebAssembly runtime choices and Emscripten/Rust WASM build targets.
- [`browser_c_engine_porting.md`](browser_c_engine_porting.md) — C/C++ browser engine porting recipe.
- [`human_vs_computer_play.md`](human_vs_computer_play.md) — Maia3 neural human modeling vs LQO/Monty-style contempt search for practical human play.
- [`search_contempt_design.md`](search_contempt_design.md) — current Play contempt settings and design provenance.
- [`engine_resource_broker_design.md`](engine_resource_broker_design.md) — CPU budgets and resource-class leases.
- [`arena_phone_memory_guard.md`](arena_phone_memory_guard.md) — constrained-device detection, Arena large-net pairing limits, and shared-pool residency.

## Artifact distribution, hosting, and models

- [`engine_artifact_distribution.md`](engine_artifact_distribution.md) — artifact/source distribution policy.
- [`netlify_engine_artifacts.md`](netlify_engine_artifacts.md) — Netlify engine artifact handling.
- [`hosted_artifacts.md`](hosted_artifacts.md) — deployed/hosted artifact inventory.
- [`cdn_artifact_caching.md`](cdn_artifact_caching.md) — CDN architecture, compression pipeline, and operational playbook.
- [`artifact_hosting_cache_strategy.md`](artifact_hosting_cache_strategy.md) — artifact hosting cache strategy.
- [`artifact_retention_rollback_policy.md`](artifact_retention_rollback_policy.md) — retention/rollback policy; enforced by `scripts/check_artifact_retention_policy.mjs`.
- [`cloudflare_r2_artifact_validation.md`](cloudflare_r2_artifact_validation.md) — R2 artifact validation.
- [`model_provenance/`](model_provenance/) — per-model provenance and derivation recipes (license load-bearing):
  - [`model_provenance/s4fix_v_ema.md`](model_provenance/s4fix_v_ema.md) — served Centipawn model, contract, search settings and strength limits.
  - [`model_provenance/s4fix_v_ema_verification.md`](model_provenance/s4fix_v_ema_verification.md) — local parity/search results, option comparison and publication cautions.
  - [`model_provenance/maia3.md`](model_provenance/maia3.md) — Maia3 upstream file, QDQ8 and graph-rewrite derivation recipes and source offer.

## Parity audits, engine ports, and upgrades

- [`cpu_engines_simd_audit.md`](cpu_engines_simd_audit.md) — SIMD ladder parity audit (40/40 across Berserk, Viridithas).
- [`plentychess_simd_audit.md`](plentychess_simd_audit.md) — PlentyChess SIMD audit (40/40, plus the f32 tail fix).
- [`reckless_simd_kernel_fixes.md`](reckless_simd_kernel_fixes.md) — Reckless SIMD kernel fixes (60/60 exact parity).
- [`lc0-search-parity-status.md`](lc0-search-parity-status.md) — browser-facing parity milestone record and native-only boundaries.
- [`lc0_search_parity_strictness.md`](lc0_search_parity_strictness.md) — what the search parity fixtures do and do not assert.
- [`stockfish_relaxed_simd_experiment.md`](stockfish_relaxed_simd_experiment.md) — Stockfish relaxed-SIMD experiment; shipped in the Stockfish corresponding-source archive.
- [`stockfish_19_upgrade.md`](stockfish_19_upgrade.md) — Stockfish.js 18.0.7 → 19.0.1: pins, networks, parity and release requirements.
- [`stormphrax_browser_port.md`](stormphrax_browser_port.md) — Stormphrax Emscripten port; shipped in the Stormphrax corresponding-source archive.
- [`plentychess_browser_port.md`](plentychess_browser_port.md) — PlentyChess Emscripten port notes.
- [`plentychess_upgrade_v8.md`](plentychess_upgrade_v8.md) — PlentyChess 8.0.0 upgrade audit.
- [`viridithas_wasi.md`](viridithas_wasi.md) — Viridithas WASI port notes.
- [`viridithas_v20_upgrade.md`](viridithas_v20_upgrade.md) — Viridithas move to v20.0.0.
- [`berserk_browser_benchmarks.md`](berserk_browser_benchmarks.md) — Berserk browser benchmarks; shipped in the Berserk corresponding-source archive.
