# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Project scaffold: `uv` + hatchling packaging, ruff, mypy `--strict`, pytest, pre-commit,
  Apache-2.0 license (BUILD_SPEC Phase 0.1).
- Configuration model with line-numbered errors, duplicate-key rejection and stable round
  trips; `clearance` CLI skeleton with all nine subcommands; JSON logging to stderr;
  `clearance.yaml.example` (Phase 0.2).
- Call model (`ToolCall`, `Argument`, `ScoredArgument`, `ScoredCall`), role taxonomy with
  default budgets, and deterministic role assignment with a once-per-(tool, argument)
  default-role warning (Phase 0.3).
- Hash-chained, append-only JSONL ledger with byte-level tamper detection by record index;
  mandatory tests that seeded secrets never reach the ledger and that no key-shaped strings
  exist in the tree (Phase 0.4).
- `clearance capture` from universal JSONL traces, OpenTelemetry GenAI span exports, and a
  record-only MCP proxy (`--mcp-upstream`) with a `clearance_set_context` side channel
  (Phase 0.5). `mcp` is an optional extra.
- `clearance init`: detects MCP configs, LangGraph projects and JSONL traces, writes a commented
  `clearance.yaml` with next steps, backs up any existing config byte-for-byte, adds
  `.clearance/` to `.gitignore`. The example config is generated from the same template
  (Phase 0.6).
- Statistics core, part 1: exact binomial tails, Clopper-Pearson one-sided bound,
  Hoeffding-Bentkus p-value, all cross-checked against scipy and by property tests (Phase 1.1).
- Statistics core, part 2: Learn-Then-Test on the committed threshold grid with multi-start
  fixed-sequence testing (one start is the literal procedure and cannot certify a continuous
  score; the default of four starts is chosen from committed evidence), a vectorised batch
  version, synthetic binormal and non-monotone scorers, the 2,000-resplit validity study and the
  MAPIE differential with results under `bench/results/` (Phase 1.2).
- Statistics core, part 3: Mondrian per-role calibration with equal or weighted δ allocation,
  the action-level union bound, and a six-role resplit study of the global guarantee
  (Phase 1.3).
- Statistics core, part 4: the certifiability floor `1 − (δ/starts)^(1/n)`, the smallest
  certifiable calibration size, the feasibility frontier `(μ − α)/(1 − α)` on the hold fraction,
  conservative display rounding, and the simulations that check both (Phase 1.4).
- Statistics core, part 5: the provisioning calculator with floor, frontier and expected
  sample size from an assumed or empirical source, each stating its resampling method; the
  binormal scorer moved into the package; a fresh-resplit check of the recommendations
  (Phase 1.5).
- Statistics core, part 6: the per-role score-distribution shift monitor (fixed-window two-sample
  KS test at a pre-declared level, recommends RECERTIFY), documented as a heuristic early warning
  with its measured false-fire and detection rates committed (Phase 1.6).
