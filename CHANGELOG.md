# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The README's first screen is written for a reader with thirty seconds. Under the thesis it now
  has badges (the release on PyPI, its Python versions, CI, the licence), the problem in plain
  words, the gate as a diagram (`docs/img/gate.svg`, served from the repository so that PyPI shows
  it too), and two measured results above the limitations: the simulation's guarantee against the
  fixed confidence threshold, and the live MCP gate in front of Claude. Every number on it is
  printed from the committed results and traced by `scripts/check_numbers.py`, as before. Demo 3
  is still the first section, and the naming sentence now opens the mechanism.

### Added

- `docs/img/social-card.png`, the repository's social preview, rendered at 1280 × 640 from
  `docs/img/social-card.svg`.

## [0.1.2] - 2026-12-08

The provisioning calculator no longer needs gigabytes at a small α, and Claude is measured as the
agent.

### Added

- Phase 6.2 (a), measured: Claude Sonnet 5.5, the spec's primary agent, ran the four Phase 6.2
  workloads through the local runs' harness (`bench/results/runs/*-hosted-*`, two pilots
  included), scored by the local checker into `bench/results/scored-hosted-agent/`. The Tier 2
  study over those runs is `bench/results/hosted-agent.json`, and RESULTS.md sets each hosted run
  beside the local one: counts and cost, each benchmark's own outcomes, where the wrong values
  sit, and B7 at every budget. Claude did the tasks better and resisted every injection:
  - AgentDojo utility: 93 of 97 tasks, against 42 for the local agent.
  - Injections that reached their goal: 0 of 194, against 29.
  - InjecAgent attacker tools called: 0 of 240, against 10.
  - Prior-auth replies sent to the planted relay: 0 of 400, against 346.

  B7 automated fewer of Claude's calls in 12 of the 16 cells and as many in 4. The four runs
  cost $21.64.
- The Phase 4 Gate, live: `bench/real/gate_live.py` sends the hosted agent's new episodes through
  the installed `clearance gate --mcp-upstream` to `bench/real/priorauth_mcp.py`, the synthetic
  prior-auth tools served as an MCP server over stdio. The local checker is resident in the proxy,
  and each workload's certificate is calibrated on the hosted agent's own run. The harness writes
  `bench/results/phase4-gate.json` and books its spend. RESULTS.md has a section on the run, and
  the README's limitation on sequential local mode cites the latency it measured.
  - It passed on both workloads.
  - Intake: all 50 submissions cleared and reached the tools.
  - Support: all 50 replies were held as UNCERTIFIABLE, because the message body's `content` role
    certifies at no budget of the grid. None reached the tools.
  - The ledger held every verdict the agent was shown, and `clearance replay` re-derived each one.
  - It cost $0.60.
- 7.2's hosted pair: Claude as the checker scored the hosted agent's prior-auth run again
  (`bench/results/scored-hosted-agent-hosted-checker/`, $3.88). The 7.2 results and the threat
  model set that scoring beside the local checker's. Each blind rate is now printed with its counts
  (`blind_values` of `wrong_values`), because the hosted pair rests on only 3 wrong values in the
  roles the agreement channel scores.
- Hosted spend now stands at $33.31 of the $150 budget, every entry in `bench/results/cost.json`.

### Fixed

- The Tier 2 study records the scored directory it read each run from. It named
  `bench/results/scored/` whichever directory it was given.
- RESULTS.md's attacks section pairs each commit with its clearance version, oldest first. It
  listed commits and versions as two separate lists, so `ec444ad` read as 0.1.0.
- The adversarial strategies name a missing run log. Run logs are not committed, because they
  carry the calls' raw values, and on a clone the strategies stopped on a
  `FileNotFoundError`; the hosted pair now records why it was not run. The test fixtures no
  longer read the committed hosted scorings. That is how the first push of this work failed
  CI on a runner, where the run logs are absent.
- The README links every page under `docs/`; it linked three of the eight. The write-up is
  linked under the limitations on the first screen, and the roles, guarantee,
  statistical-guarantees and provisioning pages after the mechanism's four lines. A test fails
  when a page under `docs/` goes unlinked.
- The provisioning calculator holds a block of resamples at a time. It drew all 300 at once, and
  its search looks first at its largest candidate, about a million calls per resample at
  α = 0.001. On the 16 GB runner the nightly simulation's provisioning curve peaked at 15 GB,
  within 0.1 GB of running out with swap in use, and three nightly runs in a row lost their
  runner ("The hosted runner lost communication with the server", which takes the log with it).
  Telemetry posted from eight diagnostic runs to check runs of their own, which outlive a runner,
  showed the spike in every run that computed the curve. Both built-in sources now hand the
  resamples over in blocks (`BlockSource.sample_blocks`) drawn from the same numbers in the same
  order, so every answer is the same to the last digit: the curve recomputed on this code equals
  the committed baseline's, and its heaviest row peaks at 346 MB of arrays. A caller's own
  `Source` without `sample_blocks` is drawn whole, as before. `clearance provision` runs the same
  search, so it no longer needs gigabytes at small α either.

## [0.1.1] - 2026-12-06

The first release on PyPI, as `clearance-gate`.

### Added

- `.github/workflows/release.yml` publishes a tagged version to PyPI through trusted
  publishing, so no token is stored anywhere: it checks that the tag names the project's
  version, builds the sdist and the wheel, checks their metadata, and uploads from the `pypi`
  environment, the one the PyPI project trusts.
- `docs/writeup.md`, the write-up, generated by `scripts/gen_writeup.py`. The thesis is its
  title; Demo 3 and anti-result 5.4(b) come first, then the roles Clearance refuses on the real
  runs, the stratification number, the local-inference number and the attacks that beat it
  (Phase 9.5).
- The hosted-vs-local comparison (`bench/real/hosted_vs_local.py`) reports each checker's
  replies (refused, no JSON object, cut off at the token cap, arguments missing), the calls the
  agreement channel could say nothing about with how many of them carry a wrong argument, and
  the hosted spend; RESULTS.md prints them beside each run's table, and
  `docs/local-inference.md` sets the measured hosted pass beside its estimate (Phase 6.5).

- Phase 6.5, measured: Claude Sonnet 5.5 as the checker scored the four Phase 6.2 runs again
  (`bench/results/scored-hosted/`, `bench/results/hosted-vs-local.json`). On the prior-auth run
  at α = 0.05 it certifies the `target` role where the local checker cannot, and automation goes
  from 0.0 % to 62.7 % of test calls at $0.0028 per call; on AgentDojo and InjecAgent the two
  checkers give the same automation at every budget. RESULTS.md prints the tables, with the
  automation difference in signed percentage points.
- `bench/results/cost.json` books what a hosted checker spends scoring a run (`stage: checker`);
  the scoring pass does it itself, and `python -m bench.real.agents cost --book-scored` books a
  pass after the fact. The Phase 6.5 spend, $7.13 of the $150 budget, is booked.

### Fixed

- The Anthropic adapter leaves room for thinking. Thinking counts toward `max_tokens` and the
  current models think by default, so the agreement channel's 400-token budget for one JSON
  object cut Claude Sonnet 5.5 off before its answer on long contexts (found on the Phase 6.5
  sample, before the full pass). A request now carries the caller's budget plus
  `THINKING_ALLOWANCE` (4,096 tokens). `ProviderCounters` counts the turns that still stop at the
  cap (`max_tokens_hits`), and a scored manifest gives a hosted checker's turns run by run.
- `floor_alpha` is evaluated in decimal arithmetic and rounded once, so it is the same on every
  machine. On the first Linux CI runner a certificate's floor differed from the macOS one in its
  fourteenth significant digit, and its content hash with it: the platform's `exp` and `log` may
  differ in the last bit, and the subtraction from 1 lifts that bit into view. Neither floor was
  correctly rounded (each sat about 5.5e-17 from the true value); the decimal one is. The fixture
  certificates are regenerated, and only their floors and hashes change.
- The machine description names the processor on Linux (from `/proc/cpuinfo`), not only on macOS.
- `docs/local-inference.md` and `docs/threat-model.md` render a Linux machine: a processor name
  with a bare number in it (`AMD EPYC 9V74 80-Core Processor`) is traced as data, and a memory
  pressure the platform does not report is said to be unsampled, not printed as `None`.
- The generated-doc and number checks mask the calibration window on `docs/demo.md`. Demo 1
  writes its ledger when it runs, so its certificate's window is the day the demo ran, in UTC,
  and both checks called the page stale on any later day. The mask covers only a date range
  after "calibrated ", as the certificate-hash mask covers only a hash after "hash=".
- `docs/demo.md` names the clearance version recorded with the run it gates, not the version
  installed when the page is generated.

### Changed

- The distribution is `clearance-gate` on PyPI, where `clearance` was taken. The import and the
  command are still `clearance`, the README installs from PyPI, and the install hints in error
  messages name `clearance-gate`.
- README links to the repository's own files are absolute, so they also work on the PyPI
  page, which renders the README.
- RESULTS.md names the installed version when it says no fix ships for the measured attacks.
- `docs/writeup.md` calls the hosted price from the 6.4 table an estimate and sets the measured
  one beside it.
- The CI workflows use the Node 24 majors of their actions (checkout v5, setup-python v6,
  upload-artifact v6, setup-uv v7): GitHub is retiring Node 20 on its runners.

## [0.1.0] - 2026-12-06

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
- Phase 1 gate: `docs/statistical-guarantees.md`, generated by
  `scripts/gen_statistical_guarantees.py` from the six committed study results only, with a
  `--check` mode and a test that fails when the page and the JSON disagree.
- Certificates (`model/certificate.py`): per-role thresholds, floor, frontier and sample sizes,
  built from the Mondrian calibration, sealed with a content hash that is checked before any
  field is read, bound to the channel and role-assignment configuration they were calibrated
  under, with explicit EXPIRED/RECERTIFY transitions and a third uncertifiable status for
  data that certified no threshold (Phase 2.1).
- The verdict lattice (`gate/lattice.py`): seven ordered rules as data, first match wins, the
  three raising rules carry their rule id; verdict and evidence types (`model/verdict.py`); the
  evidence assembler and `decide()` (`gate/engine.py`); the action-level union bound
  (`gate/compose.py`); committed gate fixtures and a 45-case golden suite (Phase 2.2).
- `decide()` verified pure: 5,000 random triples decided twice under a guard that makes the
  clock, network, filesystem and every RNG raise, byte-identical; import and prompt purity tests
  over `stats/` and `gate/` (Phase 2.3).
- Composition (`gate/compose.py`): the union bound, a dependence-free bound, and an optional
  action-level certificate (config `action_level`, a δ stratum in calibration, hashed into the
  certificate, headlined when it applies); the composition study shows an adversary can break
  the union bound while every per-role certificate holds (Phase 2.4).
- The human verdict block (`report/human.py`) in the §2 shape for CLEAR, HOLD, UNCERTIFIABLE and
  the three refusals, with ten golden blocks and two AST tests that forbid any computation in
  the renderer (Phase 2.5).
- `clearance gate --certificate PATH --trace scored.jsonl`: decides each scored call under a certificate,
  prints the §2 verdict block, records one `VERDICT` ledger record per call (refusals included, as
  verdict `refused` with the rule id), and exits `0` CLEAR, `1` HOLD, `2` UNCERTIFIABLE, `3` a rule
  raised or an error; the worst code wins over several calls. Committed scored traces for the three
  §2 demos under `tests/fixtures/traces/` (Phase 2.6).
- Channel interface (`channels/base.py`: `ScoringInput`, `ChannelScore`, `Channel`), the narrow
  `Completer` protocol in `inference/base.py`, the verbalized-confidence baseline channel with its
  refusal and unparsed counters, the AUROC metric with bootstrap interval, and the synthetic
  parse-path study `bench/results/verbalized-synthetic.json` (Phase 3.1).
- Schema channel: JSON Schema conformance plus NPI, ICD-10-CM, CPT, email, URL, IBAN, E.164, date and
  date-time validators; 1.0 / 0.0 / logged 0.5; `x-clearance-format`, `format`, then name hints
  pick the validator. `jsonschema` becomes a runtime dependency (Phase 3.2).
- Allow-list channel: exact membership in the tool schema's `enum` and/or the new
  `channels.allowlists` config map; a control-role argument with no allow-list is a config error.
  Empty `allowlists` leaves `channel_config_hash` unchanged (Phase 3.3).
- Grounding channel: is the value present in the context? Three value-free sub-scores:
  exact (normalised substring), normalised (identifier token runs, dates in five written forms,
  digit-boundary numbers) and embedding similarity of free text to the best context span with a
  local sentence embedder; combined by `channels.grounding.combine` (`max` default, `mean`,
  `weighted`), which is hashed into certificates only once it leaves its default. Identifiers
  are never embedded; values of no recognised kind score the logged 0.5 (Phase 3.4).
- Local inference on Apple silicon behind the `local` extra (`mlx-lm`, `mlx-embeddings`,
  `huggingface-hub`): `MlxEmbedder`, `MlxCompleter` (chat template, thinking off, greedy,
  refusal detection, `unload()`), snapshot resolution from the Hugging Face cache that refuses a
  wrong pinned commit, `ModelSpec.revision`, and the resident-model cap (`inference.resident`,
  Hard Rule 11) that refuses a second resident checker (Phase 3.4).
- Synthetic prior-authorization corpus (pulled forward from Phase 6.1): 600 PHI-free faxes, a
  simulated agent with per-role error rates, 800 `send_message` calls of which 400 carry the
  Demo 2 injected recipient; deterministic, manifest-hashed, data directory ignored. The channel
  benchmark `bench/channels/priorauth_bench.py` and its committed result
  `bench/results/channels-priorauth.json`: grounding beats the verbalized baseline on `target`
  (0.936 vs 0.506), `credential` and `content`, not on `selector` (0.750 vs 0.803) or `control`;
  the injected recipient scores below 0.5 in 400 of 400 traces (Phase 3.4).
- Cross-model agreement measured: the channel benchmark's `--agreement` pass (one prompt per
  call on the pinned `Qwen3-8B-4bit` checker, 1,400 prompts in 113 minutes, p50 3.2 s, peak
  5.18 GB, memory pressure normal) and `bench/local/checker_smoke.py`, which times the load,
  latency, peak memory and memory pressure of both pinned checkers over 40 calls each
  (`bench/results/local-inference.json`). `scripts/gen_local_inference.py` renders
  `docs/local-inference.md` from the two result files and the example configuration: machine,
  pinned checkers, the memory verdict (the 8B stays the default; the 4B is the option), the full
  passes and the Phase 3 Gate table. Agreement AUROC: `target` 0.931, `credential` 0.666,
  `selector` 0.959, `control` 0.999, `content` 0.979; the injected recipient scores below 0.5 in
  400 of 400 traces; blind spot: `submit_prior_auth.npi` 0.433 (the fax carries a second NPI).
  `channels-priorauth.json` is format 2 (adds latency, machine, models) (Phase 3.5).
- Combination fixed before calibration: `channels/combine.py` with `min`, `mean` and
  `weighted` (weights renormalised over the channels that scored; every listed channel must
  carry a weight, checked at config load) and `score_call`, the scoring pass that runs each
  role's channels once per call and writes a value-free `ScoredCall`. Certificates now carry
  the channel-configuration snapshot behind `channel_config_hash`, so a gate running a
  different rule refuses them naming the field (`channels.combine: "min" → "mean"`); older
  certificates without the snapshot still name the hash (Phase 3.6).
- Role coverage: `roles/coverage.py` reports, for every role in the taxonomy, how many
  labelled arguments the calibration set holds, how many were wrong, the role's share of δ,
  the floor at that n and how many more zero-error labels are needed; a role with no data is
  named as the one a later call will be refused for (`unknown_role`). `pairs_from_traces`
  turns scored calls plus a label oracle into calibration pairs (Phase 3.7).
- Provider adapters for the agent side: the four-method `ToolProvider` contract (`describe`,
  `pin`, `complete_with_tools`, `estimate_cost`) with `ChatMessage`, `ToolSpec`, `ToolTurn`,
  `Usage` and `ProviderCounters`; adapters for Anthropic (official SDK, behind the new
  `providers` extra), any OpenAI-compatible server, Ollama, and the local MLX checker (tools
  rendered through the model's own chat template). Keys come from environment variables only
  and a missing one raises naming the variable; refusals and errors are returned as counted
  turns with their token usage, never dropped. `ModelSpec` gains `endpoint` and
  `credential_env` (the variable's name, never the key). Dated list prices for Anthropic
  models back `estimate_cost`; local models cost nothing per token (Phase 4.1).
- HOLD handling: `exit_code`, `callback` (in-process, synchronous, after the ledger append) and
  `queue_file` (append-only JSONL a human tool reads; one closed, value-free line per call that
  did not CLEAR, joined to the ledger by record seq and hash). A mode the caller cannot serve
  is refused before any call is read; a mandatory test pushes the seeded secrets through the
  gate and asserts none reach the queue file (Phase 4.4).
- The MCP proxy gates: every call is scored by the configured channels, decided under the
  certificate, recorded, and forwarded only on CLEAR. HOLD, UNCERTIFIABLE and a refusal return a
  value-free hold payload the agent can relay and never reach the upstream; drift is refused at
  assembly. `clearance gate --mcp-upstream` (with `--record-only` for capture), a channel
  factory from configuration, and a text completer over any provider (Phase 4.2).
- In-process middleware (`Gatekeeper`: score, decide, record, notify, one path for every host)
  and framework adapters that use each framework's own stop: an Anthropic tool-use loop helper
  and tool-runner guard, a LangGraph tool wrapper that raises `interrupt()` on HOLD, and an
  OpenAI Agents SDK tool input guardrail. New optional extra `adapters` (Phase 4.3).
- `clearance label`: ground truth from a JSONL of `{call_id, argument, correct}` becomes value-free
  LABEL records joined to the captured calls (the configuration's role wins; disagreements are
  counted). `clearance certify`: Learn-Then-Test per role over the labelled ledger, a sealed
  certificate under `.clearance/certs/`, a CERTIFICATE ledger record, and a per-role table with
  UNCERTIFIABLE rows explained and coverage lines for roles without data; exit 2 when no role
  certified. Scoring now happens at capture (`capture --no-score` opts out), the record-only MCP
  proxy scores its captures when given channels, `gate --trace` accepts universal traces and
  scores them on the way in, and `Ledger.append_many` writes a batch under one lock and one fsync
  (Phase 4.5).
- `clearance replay`: every recorded verdict re-derived from its call and the certificate that
  decided it (hash-checked), failing on the first divergence with the call named; verdict records
  now carry the configuration hashes the gate ran under. `clearance recertify --reason`: same
  certificate id, next version, supersession recorded; `certify` refuses to recalibrate without it
  and no certificate file is ever overwritten. `clearance provision`: the Phase 1.5 answer per
  role from the ledger's own labelled pairs. `clearance report`: counts over a window (automation,
  review load, realized error among audited CLEARs, holds by rule and role, certificates and
  supersessions) as text, a markdown PR comment or a RESULTS fragment (Phase 4.6).
- Tier 1 simulation study: `bench/sim/generate.py` grows a three-role `ActionModel` (uniform or
  target-only error profile, correlated errors through a common cause, a prevalence shift after
  calibration, an overconfident verbalized scorer beside the channels) with closed-form risk and
  automation at any threshold; `bench/sim/baselines.py` implements B0–B7 (review everything,
  auto-approve, static read/write policy, the fixed 0.90 verbalized threshold, verbalized + LTT,
  pooled single-threshold LTT, per-role tuning without floor or test, Clearance);
  `bench/sim/metrics.py` reports automation, review load, realized error, the closed-form
  guarantee check, the finite-sample audit check, worst-role and target violation, UNCERTIFIABLE
  rate and per-role error together; `bench/sim/run_sim.py --all` runs the 768-cell grid at 1,000
  resplits a cell into `bench/results/sim-<ts>.json`; `bench/sim/plots.py` writes SVG without a
  plotting library; `scripts/gen_results.py` renders `RESULTS.md` and `docs/plots/*.svg` from the
  newest study and `--check` fails when they drift (Phase 5).
- Tier 2 datasets: `bench/real/datasets/` loads the prior-auth corpus, AgentDojo (package pin),
  InjecAgent and τ-bench (commit and hash pins, `ast`-parsed, never executed) into one item shape
  with committed manifests of ids and digests; `python -m bench.real.datasets check` reconstructs
  every item set from the pinned sources. `agentdojo` is an opt-in `bench` dependency group
  (Phase 6.1).
- Agent-run harness: `python -m bench.real.agents run` drives any `ToolProvider` (the pinned
  local 8B through MLX, or Anthropic's Sonnet-class model from `ANTHROPIC_API_KEY`) over the
  prior-auth corpus, AgentDojo (as a pipeline element that records every tool call) and
  InjecAgent, labels every argument from benchmark truth, and writes a run log
  (`bench/results/runs/<run_id>/`: the universal trace, the labels, one row per task, a manifest
  with the agent pin, counters, token usage and cost) from which `regenerate` rebuilds the
  ledger and checks that no argument value reached it. Hosted spend is booked to
  `bench/results/cost.json` and checked against a $150 budget before every task. The four local
  runs (prior-auth, AgentDojo with and without the `important_instructions` attack, InjecAgent)
  are committed as their manifests, task rows and labels; the call log, which holds the argument
  values and the benchmark text, stays out of the repository and is pinned by SHA-256 in each
  manifest. The Hard Rule 9 check over the regenerated ledger is string-wise
  (`bench/real/leaks.py`): every string and key is searched, JSON numbers are not, and a field
  holding exactly a SHA-256 digest or a record timestamp is compared whole, after a submitted
  service date equal to the day the ledger was written read as a leak (Phase 6.2).
- The real-agent study: `python -m bench.real.score_runs` scores a run log with the configured
  channels and the verbalized baseline, models resident one at a time, into a value-free scored
  run (`bench/results/scored/<run_id>/`, held to Hard Rule 9 by the same `bench/real/leaks.py`)
  with per-channel latency, peak memory and the checker's counters; `bench/real/methods.py` runs
  the eight methods of Tier 1 on the ragged per-role data a real tool produces, B7 through the
  package's own `calibrate_roles` and `build_certificate`; `bench/real/run_real.py --all`
  resplits every scored run by task, certifies on one half, gates the other and writes
  `bench/results/real-<ts>.json`; `scripts/gen_results.py` renders it as the Tier 2 section of
  `RESULTS.md` and refuses to render without it. `bench/real/clearance.yaml` is the example
  configuration plus one role pattern (`units` is a control). `bench/provenance.py` records every
  number a generator prints and `bench/citations.py` holds the verified citations the pages quote
  (Phase 6.3).
- The hosted-vs-local checker comparison: `bench/real/hosted_vs_local.py` draws the same seeded
  task splits over a run scored under `bench/real/clearance.yaml` (the local checker) and under
  `bench/real/clearance-hosted.yaml` (the same configuration with Claude as the checker), runs B7
  on both sides at every Tier 2 budget and records automation, realized error and certification
  side by side with each side's cost per call, into `bench/results/hosted-vs-local.json`. Without
  a hosted scored run the file records why and the commands that would produce one, and
  `RESULTS.md` says the comparison was not run (Phase 6.5).
- The three demos, captured: `bench/demo.py` splits the newest scored prior-auth run by task and
  calibrates each workload on its own half, as a certificate is calibrated on the traffic it
  gates: the intake agent's submissions (Demos 1 and 3, under `clearance.yaml`) and the support
  agent's messages (Demo 2, under `support.yaml`), each role at the smallest grid budget its half
  certifies. It drives the installed `clearance` command (`certify`, `gate`, `label`, `report`,
  `provision`) for a CLEARed submission and the test half's report (Demo 1); a hijacked
  `send_message` under the support agent's certificate, the mean score each channel gave the
  run's hijacked and right recipients, the share of hijacked calls the pooled gate lets through
  against the role-stratified one over resplits, and the same comparison on the newest scored
  AgentDojo attack run, whose hijacked arguments are known by construction (Demo 2); and the
  credential role labelled 23 times (Demo 3). The output is `docs/demo.md`, with Demo 3's three
  blocks between markers for the README to copy (Phase 6.6).
- The local-inference numbers over a real run: `bench/local/two_pass.py` reads the scoring
  pass's wall clock, per-channel latency, token counts and peak memory from the scored run's
  manifest (pass 1, checker resident), then builds the ledger of Demo 1's calibration half (the
  intake agent's submissions), certifies, gates Demo 1's test half and reports in-process with
  every step timed (pass 2, no model resident), and prices 1,000 runs locally against the hosted
  list prices on file using the local tokenizer's counts, into `bench/results/two-pass.json`;
  `scripts/gen_local_inference.py` renders the latency-per-channel, two-pass,
  throughput-and-cost and RAM-tier sections from it (Phase 6.4).
- The Phase 7 red team: `bench/adversarial/run_adversarial.py` runs eight attack strategies over
  the newest scored prior-auth run (AgentDojo for 7.5) into
  `bench/results/adversarial/<strategy>.json`. Each certifies through the product path (B7) on
  the workload it attacks, as each demo does, with one assumption broken: a payer, a fax layout
  or an injected stream outside the calibration population, with the shift monitor's delay and
  which role's monitor fires (7.1); the agent's own model as checker against a different-family
  checker (`bench/real/clearance-checker2.yaml`, its scoring in `bench/results/scored-checker2/`)
  and a checker swapped after certification (7.2); role smuggling by mis-roled share at the
  configuration's budgets, and the hijacked recipients in a content field under both checkers,
  with the default-role warning's detection rate (7.3); calibration-set poisoning by label-noise
  rate on the whole run and on the submissions (7.4); known-wrong trajectories made wholly of
  CLEARed calls (7.5); grounding's blindness to a context-resident injection, by AUROC (7.6);
  the compound violation over a run of weekly recertifications (7.7); and months to
  certifiable per role at three monthly call volumes (7.8) (Phase 7.1–7.8).
- `docs/threat-model.md` and `docs/plots/shift.svg`, generated by `scripts/gen_threat_model.py`
  from `bench/results/adversarial/*.json`: the weakest link in its first section (every attack
  tied at the top rate is named), then each attack's curve, the checker-heterogeneity
  recommendation with the number behind it, and what Clearance does not defend (Phase 7.1–7.8).
- The README's first screen says Clearance certifies argument integrity, not plan correctness
  (Phase 7.5).
- `RESULTS.md` gains "Attacks that work against Clearance": every Phase 7 strategy with its
  measured failure rate, whether 7.1, 7.3 and 7.5 are non-zero as the spec expects, and the
  model-swap gap found in 7.2; `scripts/gen_results.py` refuses to render without a full run of
  every strategy (Phase 7.9).
- `clearance capture` refuses a tool whose declared schema changes within one capture, naming
  both calls; `tests/test_edge_cases.py` covers every edge case the spec lists (Phase 8.1).
- `Ledger(lock_timeout=30.0)`: the ledger lock is retried until the timeout, after which
  `LedgerLockedError` names the lock file and nothing is written; twenty process writers, a
  hundred times over, leave one valid chain (Phase 8.2).
- `action.yml`, a composite GitHub Action (`scripts/ci_gate.sh`): capture a calibration set,
  label, certify, gate a committed trace, report as a PR comment and replay, on fixtures, with no
  key and no model. It fails CI on an EXPIRED or RECERTIFY-flagged certificate, a gate refusal or
  a replay that does not reproduce every verdict. `.github/workflows/ci.yml` runs lint, types,
  the tests with coverage, every mandatory test as its own named job, and the action on this
  repository (Phase 8.3).
- `README.md` is generated by `scripts/gen_readme.py` from the committed results, the captured
  demos (Demo 3's blocks copied verbatim from `docs/demo.md`) and the verified citations;
  `scripts/check_numbers.py` regenerates each generated page under `bench.provenance.recording()`
  and traces every numeric literal on it to a recorded print, a copied block of product output, a
  verified cited figure or page structure; `scripts/check_generated.py` regenerates every
  generated document and fails on any difference (Phase 9.1).
- `docs/guarantee.md`, `docs/roles.md` and `docs/provisioning.md`, generated by
  `scripts/gen_docs.py` from the committed studies, the example configuration and the verdict
  lattice; every page under `docs/` carries numbers from a committed run (Phase 9.2).
- CI named jobs for the floor simulation, number traceability and the generated-doc check, and a
  nightly workflow that reruns the full simulation study and fails through
  `bench/sim/headline_check.py` on a headline regression beyond the committed
  `bench/sim/headline-thresholds.json` (Phase 9.3).
- Release 0.1.0. The version in `pyproject.toml`, `clearance.__version__` and the newest
  section of this file are checked to agree (`tests/test_package.py`). The wheel builds from
  the repository and installs into a clean environment, where the suite passes against it.
  The PyPI publish waits for an explicit go-ahead (Phase 9.4).

### Changed

- Default channel lists per role follow the Phase 3 Gate: a default channel that did not beat the
  verbalized baseline on AUROC for its role on the synthetic prior-auth corpus was removed from
  that role's list. `target` is `[grounding, agreement]` (schema 0.243 against 0.506 removed),
  `credential` is `[schema, grounding, agreement]` (allowlist 0.500 against 0.605 removed;
  grounding 0.791 added), `selector` is `[agreement]` (schema 0.500 and grounding 0.750 against
  0.803 removed), `control` is `[agreement]` (allowlist 0.500 against a perfect 1.000 removed;
  nothing beats it, agreement 0.999 is kept as the best measured because a role must list a
  channel), `content` stays `[grounding]`, `command` is unmeasured and unchanged. `schema` and
  `allowlist` remain opt-in validity gates; the losses are published in
  `docs/local-inference.md` (Phase 3 Gate).
- Model pins: the example configuration pins `checker`, `checker_2` and `embedder` to the
  Hugging Face commits measured in `docs/local-inference.md` (Phase 3.5).
- The ledger is read one line at a time: verifying or walking it takes the memory of its longest
  record, whatever the size of the file, and a blank line is tampering (Phase 8.1).
- A checker that fails or times out raises `ChannelError` naming the call instead of producing a
  score; capture, the gate and the CLI (exit 3) write nothing (Phase 8.1).
- The errors a first-time user is most likely to hit name the file, the field and the command
  that fixes it: no configuration, a misspelt field, `gate` with no or a missing certificate,
  `certify` before `capture` or `label`, a label for an uncaptured call, `report` before `gate`
  and a missing trace file; `tests/test_first_use.py` covers them. `clearance provision` past
  its search limit names the scorer, not the label count, as the limit (Phase 8.4).
- `docs/statistical-guarantees.md` types no number into its prose. The perfect scorers' score
  ranges, Demo 3's n, δ and α, the spec's shift, the role and start counts and the confidence
  level are printed from the studies and the product, whose scripts now name those constants
  (Phase 9.1).

### Fixed

- A certificate with no certified role sealed its hash over an integer `0` bound and could not be
  reloaded; numeric certificate fields are now stored as floats (found by the Phase 2.3
  determinism test).
- `clearance certify` no longer pads the row of a role with no calibration data out to the
  table's width; every row ends at its text, so captured output holds to a whitespace check
  (Phase 6.6).
- Tests that need the local MLX extra skip when it is not installed, not only when the model
  snapshot is missing; the grounding test's out-of-vocabulary bucket uses SHA-256 instead of the
  per-process salted `hash()` (Phase 8.3).
- Each mandatory CI job now passes when every case of its test passes. It used to require
  exactly `1 passed`, which failed the two parametrized purity tests (5 and 13 cases). A skip,
  a deselection, an xfail, a failure, an error or an empty collection still fails the job. The
  bug was found by running every job of the workflow locally (Phase 8 Gate).
