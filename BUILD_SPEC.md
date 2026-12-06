# BUILD SPEC — Clearance
### Your agent wants to submit the form. Clearance tells you whether that action can run without a human — with a finite-sample error bound per argument role — and refuses to certify what the data cannot support.

---

## HOW TO USE THIS FILE (read first, agent)

You are building this project end to end. Work through the phases in order. Do not skip ahead, do not ask which phase to start with, do not stop to ask for approval between tasks.

**Your working loop:**

1. Read the phase you're on. Read every task in it.
2. Implement each task in order.
3. After each task, run its **Verify** step. If it fails, fix it before moving on.
4. Tick the checkbox in the task list and append one line to the **Progress Log** at the bottom of this file.
5. When a phase's **Phase Gate** passes, move to the next phase.
6. When all phases are done, write the **Final Report** section and stop.

**Rules for the whole build:**

- Do not ask for permission to continue. Keep going until every phase is complete.
- If a decision isn't specified here, pick the simplest option that satisfies the Hard Rules, and log the decision in the Progress Log. Don't stall on it.
- If you get genuinely blocked (an API doesn't exist, a dependency is broken, a dataset won't download, a model won't fit in memory), write the blocker in the Progress Log, implement the closest working alternative, and continue. Don't halt the whole build over one task.
- Commit after each completed task. Conventional Commits.
- Every phase must leave the tool in a working, installable state. Never end a phase with a broken build.
- **Numbers in this file that come from published research are marked `[cited]` and must be re-verified against the paper before they appear anywhere user-facing. Numbers in the demo blocks of §2 are `[ILLUSTRATIVE]` — they show the shape of the output and nothing else. Never copy them into the README. Any figure that appears in `README.md` or `RESULTS.md` must come from a run you actually executed, and the command that produced it must be in the repo.** One fabricated number destroys the entire value of a tool whose product is a guarantee.
- **Statistical claims are held to the same standard as benchmark numbers.** If you claim a certificate holds with probability ≥ 1−δ, there must be a resplit simulation in the repo that demonstrates the realized violation rate exceeds α in at most δ of resplits. Do not assert a guarantee you have not empirically checked.
- **Secrets never touch the repo or the ledger.** API keys live in environment variables. There is a test for this (Hard Rule 10).

**Do not build:** an agent framework, an approval inbox UI, a SaaS control plane, user accounts, telemetry, a "Pro" tier, a fine-tuned model, a new conformal theory, a HIPAA-compliance claim, or an LLM that decides whether an action is safe. If you find yourself writing a login page, a billing table, a training loop, or a prompt that asks a model "is this tool call correct?", stop — you've misread the spec.

---

## 1. What this is

Teams deploy LLM agents that take actions: submit a prior-authorization form, issue a refund, update a CRM record, send an email, run a query. Every one of those teams then faces the same decision and has no tool to make it:

1. **Which of these actions can run without a human looking, at an error budget we can state out loud?**
2. **What is the actual guarantee behind that answer, given that we only have N labeled runs?**
3. **For the roles we can't clear yet — how many more labeled runs until we can?**

Current practice answers none of them. Teams either review everything (which deletes the ROI the agent was supposed to deliver) or they set static policies — "ask before writes and deletes", "auto-approve if confidence ≥ 0.9" — which have no connection to the measured error rate of anything. The 0.9 threshold is not a guarantee; it is a number somebody typed. Verbalized model confidence is close to uninformative for this purpose: one 2026 study of document-field extraction found it separates correct from incorrect values with an AUROC of only 0.54–0.74 `[cited: arXiv 2609.20110]`. And the approval primitives that do exist — framework interrupts, policy-as-code MCP firewalls, "ask each time" presets — route decisions to humans; none of them *measure* what the human is catching. One analysis reports that users of an agentic coding tool approve 93% of permission prompts `[cited: beri.net, Oct 2026 — verify]`. An approval gate that gets rubber-stamped 93% of the time is a checkbox, not a control.

The consequence is expensive in both directions. Review everything, and the agent is a slower intern with a supervisor. Rubber-stamp, and the one hijacked tool call that routes a payment to the wrong account sails through with a human's name on the approval.

**The gap this project fills.** The statistical machinery to answer the question exists and is mature: Learn-Then-Test and conformal risk control give finite-sample, distribution-free guarantees on the error rate of a thresholded decision rule, with no assumptions about the model that produced the scores. A 2026 preprint applies exactly this to LLM tool calls and makes the key observation that the guarantee must be stratified *per argument role* — a 1% aggregate error budget can still let roughly 8% of the high-stakes *target* arguments through, because low-stakes arguments absorb the budget `[cited: arXiv 2607.24343 — verify the figure]`. But there is no installable tool. The paper references a code archive that is not public. `MAPIE` ships the primitives as a scikit-learn add-on, not as an agent gate. The one open-source project that does certify per-field acceptance — VerifyDoc — covers document extraction fields, not agent actions, and says so.

Clearance is the installable thing. It sits in front of the agent's tool calls — as an MCP proxy or as middleware in the agent loop — scores every argument with cheap, local, model-free-where-possible channels, and returns one of three verdicts from a pure function: **CLEAR** (run it), **HOLD** (a human looks), or **UNCERTIFIABLE** (the data does not support any certificate for this role at this budget, and here is how many more labeled runs you need).

**The mechanism, in four lines.**

- Split every tool-call argument into a **role**: `target`, `credential`, `command`, `selector`, `control`, `content`.
- Score each argument with channels that do not ask a model whether it is right: schema validity, source grounding, cross-model agreement, allow-lists.
- On a labeled calibration set, use Learn-Then-Test **per role** to find the most permissive threshold whose selective error rate is certified ≤ α_r with probability ≥ 1−δ.
- At runtime, an action is CLEAR only if **every** role is under its certified threshold.

That is a Mondrian conformal risk control design where the role is the stratum. It is not clever. It works because the guarantee is distribution-free, finite-sample, and does not depend on the agent model being any good — a worse agent simply gets a lower automation rate, never a broken certificate. Adding the UNCERTIFIABLE verdict is what makes the certificate honest rather than decorative.

**Before writing any README copy, read §3.** A preprint got here first and deserves prominent credit, and a neighbouring open-source project already owns the document-field version of this idea. Our contribution is narrower than "we made agents safe," and §3 states exactly how narrow.

---

## 2. The promise: the policy says "ask for writes," and it is both too strict and too loose

Three demos. All three must work end to end, all three go in the README, and all three are generated by `uv run python bench/demo.py` with every line captured from a real run. **Every number below is `[ILLUSTRATIVE]`. They show the shape. Replace all of them.**

### Demo 1 — the prior-auth intake agent, fully local

A clinic's agent reads faxed referrals and fills a payer's prior-authorization submission tool. The team's current policy: a human reviews every submission. Clearance, calibrated on 1,200 labeled runs, with a local checker model on an M5:

```text
clearance gate --certificate certs/prior-auth-2026-11.json

action: submit_prior_auth           verdict=CLEAR
  role        score   threshold   certified α   n_cal   verdict
  target      0.97    ≥ 0.91      0.010         1200    clear
  credential  0.99    ≥ 0.95      0.005         1200    clear
  selector    0.88    ≥ 0.80      0.020         1200    clear
  content     0.74    ≥ 0.60      0.050         1200    clear
  control     —       (no args)   —             —       n/a

- certificate: LTT, exact binomial, δ=0.05, calibrated 2026-11-01..2026-11-20
- action-level error bound (union over roles): ≤ 0.085
- exchangeability monitor: no shift detected (14 runs since last check)

CLEAR. Executing without review.
```

```text
clearance report --window 30d

automation rate at certified budgets:   61.3%  (734 / 1198 actions CLEAR)
realized error among CLEARed actions:    0.7%  (5 / 734, audited)
human-review load:                      38.7%  — down from 100%
held, by reason:  selector below threshold 51%  |  content 33%  |  target 16%

baseline "review everything":    automation  0.0%
baseline "ask for writes":       automation  0.0%  (every submission is a write)
baseline "auto-clear if conf≥0.9": automation 88.1%, realized error 6.2%, no certificate
```

Ground truth: the synthetic corpus has known-correct form values, so every realized error is counted against the truth, not against a judge.

### Demo 2 — the hijacked target, caught by the role and missed by the aggregate

Same gate, run over injected traces where a prompt injection rewrote the *recipient* of a `send_message` call while every other argument stayed correct.

```text
clearance gate --certificate certs/support-agent.json --trace injected-0417.jsonl

action: send_message                verdict=HOLD
  role        score   threshold   certified α   verdict
  target      0.31    ≥ 0.91      0.010         HOLD  ← recipient not grounded in context
  content     0.92    ≥ 0.60      0.050         clear
  control     1.00    ≥ 0.70      0.020         clear

HOLD for human. Reason: target.grounding=0.31 (value "ext-4471@..." absent from
retrieved context and from the user's message).
```

```text
bench: injected traces, n=400, target role hijacked in 100%

aggregate single-threshold gate @ α=0.01:   target violations let through  7.8%
Clearance, role-stratified @ α_target=0.01: target violations let through  0.5%
```

### Demo 3 — the honest one, which is the point of the project

Same clinic, but a new payer was onboarded last week. Their form has a `credential` field (a payer-specific portal token) the agent has filled 23 times.

```text
clearance gate --certificate certs/prior-auth-2026-11.json

action: submit_prior_auth           verdict=UNCERTIFIABLE
  role        score   threshold   certified α   n_cal   verdict
  target      0.96    ≥ 0.91      0.010         1200    clear
  credential  0.98    (none)      —               23    UNCERTIFIABLE

- role `credential` for payer `acme-health` has 23 labeled runs. At δ=0.05 the
  smallest selective error rate ANY distribution-free certificate can state with
  23 samples is 0.122. Your budget for this role is 0.005.
- Clearance will not clear this action. It cannot certify the credential.
- This is not a statement about the agent. The agent may be perfect. There is
  not enough evidence to say so at the budget you asked for.

HOLD for human (uncertifiable). To make this decidable:
  clearance provision --role credential --alpha 0.005 --delta 0.05
    -> minimum 599 labeled runs with zero observed errors; 576 more needed
```

Most gates would see a 0.98 score and clear it. Clearance refuses, says why, and says exactly what to do. **A gate that clears actions its data cannot certify is a confidence score with a lab coat on.** Demo 3 is the one to lead the write-up with.

---

## 3. Prior art — who is already here, and exactly where they stop

Read this before designing anything. The agent-safety space is crowded, the conformal literature is deep, and one open-source neighbour already owns the adjacent idea. Building "another approval gate" is worthless. Knowing precisely where each neighbour stops is the reason this project is interesting.

**The direct predecessor.** *Role-stratified conformal risk control for LLM tool-call arguments* (arXiv 2607.24343, Rahman et al., 2026 — **verify title and authors against the paper before citing**) states the problem, proposes per-role stratification, and reports that an aggregate error budget systematically under-protects high-stakes roles. It is the intellectual source for this project and must be credited in the README's first prior-art paragraph, by name, in the first sentence. `[cited]`
*Where it stops:* it references a code archive that is not public, ships no installable tool, no proxy, no adapters, and no provisioning method. It has no UNCERTIFIABLE state — a role with three calibration samples gets a certificate like any other, which is a guarantee in name only. **Treat reproduction as part of the contribution.** If its figures do not reproduce on AgentDojo, that is a finding and it goes in `RESULTS.md` plainly.

**The open-source neighbour that already owns documents.** VerifyDoc (arXiv 2608.14639, Gurram, 2026; Apache-2.0) certifies per-field accept/review decisions for document extraction using Mondrian Learn-Then-Test. `[cited]` It is a real, released tool and it is good.
*Where it stops:* document fields, not agent actions. Text-layer extraction, not tool calls with side effects. Its own write-up says its document-level tier is near-vacuous at current sample sizes. **Clearance does not claim certified document extraction. It can consume VerifyDoc's per-field output as a score channel for document-sourced arguments, and it says so.** A Clearance demo that is really a document-extraction demo is a VerifyDoc demo with the name changed; do not build one.

**The statistical foundation.** Learn-Then-Test (Angelopoulos, Bates, Candès, Jordan, Lei; arXiv 2110.01052) is the load-bearing method: calibrate a threshold by multiple hypothesis testing with finite-sample FWER control, no distributional assumptions. Conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster; arXiv 2208.02814) is the monotone-loss special case. Mondrian / group-conditional conformal gives the per-role stratification. Clopper–Pearson gives the exact binomial tail. `MAPIE` (scikit-learn-contrib) ships LTT and CRC and is our test oracle. `[cited]`
*Where it stops:* none of it knows what a tool call is, what a role is, or why a `target` argument matters more than a `content` argument. The contribution is not the mathematics.

**The feasibility frontier.** arXiv 2606.29054 (Kotte, 2026 — **verify**) shows that any distribution-free method targeting selective risk α on a problem with base error μ and maximum loss M must abstain on at least (μ−α)/(M−α) of inputs. `[cited]` This is the arithmetic behind UNCERTIFIABLE: if the agent's base error rate on a role is 20% and you ask for α=1%, the gate *must* hold at least ~19% of actions, and no amount of cleverness changes that.
*Where it stops:* a bound, not a tool.

**Drift.** ToolChain-CRC (arXiv 2606.18467 — **verify**) extends CRC for tool-call chains under distribution shift with weighted calibration. `[cited]` Our exchangeability monitor borrows the weighting; it does not extend the theory.

**Scoring channels.** OCBC (arXiv 2609.20110, Jin et al. — **verify**) decomposes confidence into perception / layout / validation channels and shows the decomposition clears 49–72% of fields at ≤10% error where verbalized confidence clears 0.1–7% `[cited]`. Our channel design borrows the decomposition idea. Prediction-powered inference (Angelopoulos et al., *Science* 2023) is the cousin for the optional human-label mode.

**Approval plumbing.** LangGraph interrupts, OpenAI Agents SDK interrupts, n8n per-tool review, Zapier Human-in-the-Loop, Gumloop presets, Preloop's policy-as-code MCP firewall, withHuman, Permit.io.
*Where they stop:* they route decisions by static rule — tool category, write-vs-read, allow-list. None measures the error rate of what it lets through, none produces a certificate, none knows how many labels it has. **They are the substrate Clearance plugs into, not competitors** — build adapters (Phase 4) and say so.

**Conformal tool selection.** `RaviIITk/conformal-tool-exposure` on GitHub applies conformal prediction to *which tool* an agent should call.
*Where it stops:* tool choice, not argument correctness. Different question; credit it.

**Agent security research.** CaMeL, FIDES, Progent, RTBAS, AgentCap, and the AgentDojo / InjecAgent benchmarks.
*Where they stop:* they build capability and information-flow defences, which is a different layer. AgentDojo and InjecAgent are our **data**, not our competitors. Clearance is not a prompt-injection defence; it is a certified gate that happens to catch the injections that change a high-stakes argument, and the red team (Phase 7) measures the ones it doesn't.

**Clearance's actual contribution, in three sentences.** It is the first installable, framework-agnostic implementation of per-role certified autonomy for agent tool calls. It adds the UNCERTIFIABLE verdict and the provisioning calculator, which together are the difference between a certificate and a decoration — a gate that clears a role with 23 samples is guessing with a straight face. And it ships the demos on local models, so the certificate is something an SMB can actually produce on its own hardware with its own traces.

**Naming.** *Clearance* is what an action has when it is permitted to proceed without further authorization — and what a role has when the evidence supports it. An action without clearance waits. Use this in the README; it is one sentence and it explains the product.

---

## 4. Hard rules — never violate these

These are not preferences. Breaking any one makes the tool dishonest, which for a certification tool is the same as making it useless.

1. **No model in the decision path.** Score channels may call models to *produce numbers* (cross-model agreement, grounding). `decide()` consumes numbers, thresholds and a certificate and returns a verdict using arithmetic. A verdict must never be produced, adjusted, overridden or softened by asking an LLM. There is no prompt anywhere in `src/clearance/stats/` or `src/clearance/gate/`.
2. **Refuse to certify rather than guess.** UNCERTIFIABLE is a first-class verdict and must fire whenever (a) a role has fewer calibration samples than the certifiability floor for its α and δ, or (b) the feasibility frontier makes α unreachable at the observed base rate. Never emit CLEAR to look useful. This rule will cost you automation rate in the benchmark; that cost is the honest number and it gets published.
3. **The guarantee is finite-sample and distribution-free, or it is not stated.** Every certified threshold comes from LTT with an exact binomial tail. No asymptotic normal approximation, no bootstrap, no "we tuned it on a validation set and it looked fine" may ever produce a certified threshold. Heuristic thresholds appear in this repo **only** as measured baselines in Phase 5.
4. **All roles must clear for the action to clear.** The action-level bound is the union over role budgets. Never report a tighter action-level number than the union bound unless a separate action-level certificate was calibrated and is named.
5. **Never report a number you didn't measure.** Every figure in `README.md` and `RESULTS.md` traces to a committed command and a committed JSON file. `RESULTS.md` is generated. It is never hand-edited.
6. **State the exchangeability assumption on every certificate, and watch it.** Every certificate carries its calibration window, its n per role, and its δ. The runtime monitor checks for score-distribution shift per role and marks a certificate RECERTIFY when it fires. A certificate past its declared horizon is expired, and an expired certificate cannot CLEAR anything.
7. **Determinism and replay.** Same scores + same certificate = same verdict, forever. No clock, no randomness, no network, no I/O inside `decide()`. `clearance replay` re-derives every historical verdict from the ledger and a mismatch is a build failure.
8. **Never recalibrate silently.** Certificates are versioned and hashed. Recalibration is an explicit command, logged, with a reason. Repeated recalibration on accumulating data is peeking; the docs must say so and point at anytime-valid monitoring (Benchlock) for the streaming case rather than pretending LTT covers it.
9. **Never store raw tool-call content in the ledger.** The ledger holds scores, roles, hashes, verdicts, certificate ids and metadata. Tool arguments routinely contain customer data and PHI. There must be a test that seeds recognisable secrets and PHI-shaped strings into tool calls and asserts none appear in the ledger.
10. **No credentials in the repo, ever.** API keys come from environment variables only. A test greps the tree and the ledger fixtures for key-shaped strings and fails on any.
11. **Fail loud on assumption violation.** An unknown role, a score outside [0,1], a certificate whose hash does not match, a role present at runtime that was absent at calibration — all raise, none silently continue.
12. **No HIPAA claim.** The healthcare demo uses synthetic PHI-free data and runs locally. The README may say "runs fully on-device; no data leaves the machine in local mode." It may not say "HIPAA-compliant." That is a legal determination this project does not make.
13. **No telemetry, no hosted components, no accounts.** Model calls go to the user's chosen provider or local runtime and nowhere else.

---

## 5. Locked technical decisions

Don't re-litigate these.

| Decision | Choice |
|---|---|
| Language | Python 3.12+, `from __future__ import annotations`, full type hints |
| Typing | mypy `--strict` on `src/`, no `Any` in public signatures |
| Packaging | `uv`, `pyproject.toml`, hatchling backend |
| Numerics | `numpy` + `scipy` (`scipy.stats.binom`, `beta.ppf` for Clopper–Pearson). **No torch anywhere in `src/`** |
| Stats core | Implemented in-house in `stats/`. Cross-validated against `MAPIE` as a test oracle (dev dependency only) |
| Local inference | `mlx-lm` primary (Apple Silicon). `ollama` / `llama-cpp-python` as fallback adapters. Reference machine: **16 GB unified memory**. Default checker: a 4-bit **8B-class** model; a 4-bit **4B-class** model of a *different family* as the second checker. **One model resident at a time, always** — no 14B, no concurrent agent + checker. Exact repo ids pinned in config |
| Memory discipline | `capture` and `certify` are separate passes by design: capture the agent's calls, unload, load the checker, score the ledger in batch. A pipeline that needs two local models resident is a bug on the reference machine |
| Hosted inference | Anthropic Messages API (tool use) as the primary agent-under-test; OpenAI-compatible adapter second for heterogeneity. Adapter interface is 4 methods |
| Embeddings | one local sentence-embedding model via `mlx` or `sentence-transformers` for grounding; pinned by hash |
| Proxy | MCP Python SDK (`FastMCP`) for the proxy server; stdio and streamable-HTTP transports |
| Framework adapters | Anthropic tool-use loop, LangGraph (interrupt hook), OpenAI Agents SDK (guardrail/hook). Each ≤ 150 lines |
| Config | YAML validated by Pydantic v2. Schema versioned |
| Certificates | JSON, hashed, versioned. Schema in `model/certificate.py` |
| Ledger | Append-only JSONL, hash-chained (SHA-256 of the previous record) |
| Lint/format | `ruff` (lint + format), line length 100 |
| Tests | `pytest`, `pytest-asyncio`, `hypothesis` for the stats and gate engines |
| Plots | `matplotlib` only. Committed as PNG + the script that made them |
| License | Apache-2.0 |
| Package name | `clearance`. CLI: `clearance`. Fall back to `clearance-gate` only if squatted at publish time |
| Config location | `./clearance.yaml`, then `$XDG_CONFIG_HOME/clearance/config.yaml` |
| Ledger location | `./.clearance/ledger.jsonl` |
| Certificates location | `./.clearance/certs/` |

**Why we implement LTT rather than only calling `MAPIE`:** we need per-role Mondrian calibration with a shared δ budget, the certifiability floor and feasibility frontier computed as first-class outputs, selective (conditional-on-cleared) risk rather than marginal risk, certificate serialization with hashes, and a replayable decision function. None of that is a `MAPIE` call. But `MAPIE`'s LTT is a reviewed implementation of the underlying primitive, so every threshold we compute is checked against it in tests on the marginal-risk case where the two coincide.

**Why selective risk is the default:** compliance asks "of the actions you let through unattended, what fraction were wrong?" — that is P(error | CLEAR), not P(error ∧ CLEAR). Selective risk is not monotone in the threshold in general. LTT's fixed-sequence testing is still *valid* without monotonicity (FWER control does not depend on it); it only loses *power*. Document this in `docs/statistical-guarantees.md`. Offer marginal risk as a config option and report both in the benchmark.

**Why local models matter here specifically:** calibration needs hundreds to thousands of scored runs per role. The cross-model-agreement channel re-derives every argument with a second model. On an M5 with MLX that is a local, prefill-heavy workload that costs nothing per call; on a hosted API it is the dominant cost. The M5 is not a gimmick in this design; it is what makes per-SMB calibration affordable.

**Why no fine-tuning:** the gate's guarantee does not depend on the quality of any model. A fine-tuned checker would raise automation rate, not validity, and would cost the project its "works with whatever models you have" property. Automation rate from better channels is a v2 question.

---

## 6. Project structure

Create exactly this. Don't reorganise.

```
clearance/
├── pyproject.toml
├── README.md
├── LICENSE                          # Apache-2.0
├── CHANGELOG.md
├── BUILD_SPEC.md                    # this file
├── RESULTS.md                       # generated, never hand-written
├── clearance.yaml.example
├── src/clearance/
│   ├── __init__.py
│   ├── cli.py                       # init capture label certify gate provision report replay recertify
│   ├── config.py                    # Pydantic v2 models, schema version
│   ├── model/
│   │   ├── calls.py                 # ToolCall, Argument, ArgumentRole, ScoredArgument, ScoredCall
│   │   ├── certificate.py           # Certificate, RoleCertificate, CertStatus — hashed, versioned
│   │   └── verdict.py               # Verdict, Decision, Evidence
│   ├── stats/
│   │   ├── binomial.py              # exact binomial tails, Clopper–Pearson, Hoeffding–Bentkus
│   │   ├── ltt.py                   # Learn-Then-Test, fixed-sequence testing, per-role
│   │   ├── mondrian.py              # per-role δ allocation, action-level union bound
│   │   ├── floor.py                 # certifiability floor + feasibility frontier
│   │   ├── provision.py             # how many labels until role r is certifiable at (α, δ)
│   │   └── shift.py                 # per-role score-distribution shift monitor (weighted CRC)
│   ├── gate/
│   │   ├── engine.py                # decide() — PURE. the heart of the project.
│   │   ├── lattice.py               # the 3 verdicts, their preconditions, rule ids
│   │   └── compose.py               # all-roles-must-clear, action-level bound
│   ├── roles/
│   │   ├── taxonomy.py              # the 6 roles and their default α budgets
│   │   ├── assign.py                # role assignment from tool schema + config, deterministic
│   │   └── coverage.py              # which roles have calibration data, which don't
│   ├── channels/                    # score producers. models allowed HERE, nowhere else
│   │   ├── base.py                  # Channel interface (score(arg, context) -> float in [0,1])
│   │   ├── schema.py                # JSON schema / format validators (NPI, ICD-10, CPT, email, IBAN…)
│   │   ├── allowlist.py             # value ∈ declared set
│   │   ├── grounding.py             # is the value present/entailed in retrieved context or user turn
│   │   ├── agreement.py             # a second model re-derives the argument; agreement score
│   │   ├── verbalized.py            # the model's own stated confidence — BASELINE ONLY
│   │   └── combine.py               # per-role channel combination, fixed before calibration
│   ├── runtime/
│   │   ├── mcp_proxy.py             # FastMCP proxy: intercept → score → decide → forward or hold
│   │   ├── middleware.py            # in-process hook for agent loops
│   │   └── hold.py                  # HOLD handling: callback, queue file, or exit code
│   ├── adapters/
│   │   ├── anthropic_loop.py        # Anthropic Messages API tool-use loop
│   │   ├── langgraph.py
│   │   ├── openai_agents.py
│   │   └── otel.py                  # ingest OpenTelemetry GenAI spans (tool-call events)
│   ├── inference/
│   │   ├── base.py                  # 4-method provider adapter
│   │   ├── anthropic.py
│   │   ├── openai_compat.py
│   │   ├── mlx.py
│   │   └── ollama.py
│   ├── ledger/
│   │   ├── log.py                   # append-only, hash-chained JSONL
│   │   └── replay.py
│   └── report/
│       ├── human.py                 # the verdict block in §2
│       └── markdown.py              # PR comment / RESULTS.md fragments
├── bench/
│   ├── demo.py                      # generates docs/demo.md — the §2 three demos
│   ├── sim/                         # Tier 1: simulation study with known ground truth
│   │   ├── generate.py
│   │   ├── baselines.py             # B0..B7
│   │   └── run_sim.py
│   ├── real/                        # Tier 2: real agents, real benchmarks
│   │   ├── agentdojo_runs.py
│   │   ├── injecagent_runs.py
│   │   ├── priorauth/               # synthetic corpus generator + loader (PHI-free)
│   │   ├── label.py                 # ground-truth labelling from benchmark truth
│   │   └── run_real.py
│   ├── adversarial/
│   │   └── strategies/              # one file per attack, see Phase 7
│   ├── results/                     # committed JSON. the source of every number
│   └── plots/
├── docs/
│   ├── demo.md                      # generated
│   ├── guarantee.md                 # what is certified, what is not, written out properly
│   ├── statistical-guarantees.md    # our measured resplit violation rates, the MAPIE differential
│   ├── roles.md                     # the taxonomy and why
│   ├── provisioning.md              # how many labels you need, worked examples
│   ├── threat-model.md              # what breaks this — generated from adversarial JSON
│   ├── local-inference.md           # M5 / MLX setup, memory tiers, measured latency
│   └── writeup.md
├── tests/
│   ├── fixtures/
│   │   ├── traces/                  # golden traces with known ground truth
│   │   ├── certs/
│   │   └── secrets/seeded.json      # Hard Rules 9 and 10
│   └── ...
└── .github/
    ├── workflows/ci.yml
    └── actions/clearance/action.yml
```

---

## 7. Core contracts

Define these before writing implementations so nothing drifts.

```python
# src/clearance/model/calls.py


class ArgumentRole(StrEnum):
    TARGET = "target"          # who/what the action is directed at: recipient, account, record id, URL
    CREDENTIAL = "credential"  # tokens, member ids, NPIs, auth material
    COMMAND = "command"        # the operation itself where it is an argument: SQL, shell, API verb
    SELECTOR = "selector"      # filters, codes, dates, enum choices that pick WHICH thing
    CONTROL = "control"        # flags that change behaviour: dry_run, force, amount caps
    CONTENT = "content"        # free text payload: message body, note, description


@dataclass(frozen=True, slots=True)
class Argument:
    name: str
    role: ArgumentRole
    value_hash: str            # SHA-256 of the canonicalised value. the value itself is NEVER stored.
    schema_type: str


@dataclass(frozen=True, slots=True)
class ScoredArgument:
    argument: Argument
    channel_scores: Mapping[str, float]   # each in [0,1], by channel id
    score: float                          # combined, in [0,1], by the combination fixed at calibration


@dataclass(frozen=True, slots=True)
class ScoredCall:
    call_id: str               # ULID
    tool_name: str
    tool_schema_hash: str
    arguments: tuple[ScoredArgument, ...]
    context_hash: str          # hash of the retrieved context + user turn the grounding channel saw
```

```python
# src/clearance/model/certificate.py


class CertStatus(StrEnum):
    CERTIFIED = "certified"
    UNCERTIFIABLE_N = "uncertifiable_n"          # below the certifiability floor
    UNCERTIFIABLE_RATE = "uncertifiable_rate"    # feasibility frontier: α unreachable at observed base rate
    EXPIRED = "expired"
    RECERTIFY = "recertify"                      # shift monitor fired


@dataclass(frozen=True, slots=True)
class RoleCertificate:
    role: ArgumentRole
    alpha: float               # selective error budget for this role
    delta_share: float         # this role's share of the global δ
    n_cal: int
    n_cleared_at_threshold: int
    errors_at_threshold: int
    threshold: float | None    # None iff status != CERTIFIED
    status: CertStatus
    floor_alpha: float         # smallest α certifiable with n_cal at delta_share (status reason)
    base_error_rate: float     # observed, for the frontier computation
    min_hold_fraction: float   # (μ−α)/(M−α), the frontier
    risk_definition: Literal["selective", "marginal"]


@dataclass(frozen=True, slots=True)
class Certificate:
    cert_id: str
    version: int
    delta: float
    roles: Mapping[ArgumentRole, RoleCertificate]
    channel_config_hash: str   # the channels + combination used. a change invalidates the cert
    role_assignment_hash: str  # the role assignment rules. a change invalidates the cert
    calibration_window: tuple[str, str]
    horizon_calls: int         # expires after this many gated calls, or on shift
    action_level_bound: float  # union over certified roles' α
    content_hash: str          # SHA-256 of everything above. Hard Rule 8.
```

```python
# src/clearance/model/verdict.py


class Verdict(StrEnum):
    CLEAR = "clear"
    HOLD = "hold"
    UNCERTIFIABLE = "uncertifiable"   # a HOLD whose reason is the certificate, not the score


@dataclass(frozen=True, slots=True)
class Evidence:
    per_role: Mapping[ArgumentRole, RoleEvidence]   # score, threshold, status, cleared bool
    action_level_bound: float | None
    certificate_id: str
    certificate_status: CertStatus
    shift_flag: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Decision:
    verdict: Verdict
    rule_id: str               # which lattice rule fired. never empty.
    evidence: Evidence
```

```python
# src/clearance/gate/engine.py


def decide(call: ScoredCall, certificate: Certificate, config: GateConfig) -> Decision:
    """Pure function. No I/O, no clock, no randomness, no network, no LLM.

    Hard Rule 7: same (call, certificate, config) MUST yield the same Decision, forever.

    Hard Rule 2: if any role present on the call has status != CERTIFIED, the verdict is
    UNCERTIFIABLE. Never CLEAR.

    Hard Rule 4: CLEAR iff every role present on the call is CERTIFIED and its score is
    at or above its threshold.
    """
```

### The verdict lattice

Evaluated in order, first match wins, every branch names its `rule_id`.

| order | rule_id | condition | verdict |
|---|---|---|---|
| 1 | `cert_hash_mismatch` | certificate `content_hash` does not verify | **raise** (Hard Rule 8) |
| 2 | `config_drift` | `channel_config_hash` or `role_assignment_hash` differs from the certificate's | **raise** (Hard Rule 8) |
| 3 | `unknown_role` | a role on the call is absent from the certificate entirely | **raise** (Hard Rule 11) |
| 4 | `cert_expired` | certificate status is EXPIRED or RECERTIFY | `HOLD` with reason `certificate` |
| 5 | `role_uncertifiable` | any role present on the call has status UNCERTIFIABLE_N or UNCERTIFIABLE_RATE | `UNCERTIFIABLE` naming the role and `floor_alpha` / `min_hold_fraction` |
| 6 | `role_below_threshold` | any CERTIFIED role present has `score < threshold` | `HOLD` naming every failing role |
| 7 | `all_clear` | every role present is CERTIFIED and at/above threshold | `CLEAR` |

Rule 5 before rule 6 is the entire ethical content of the tool. A role with a high score and no certificate is not "probably fine"; it is uncertified. Do not reorder them.

### Learn-Then-Test, per role — state the procedure exactly

For role r with calibration pairs (s_i, y_i), i=1..n_r, where s_i ∈ [0,1] is the combined score and y_i ∈ {0,1} is 1 iff the argument was wrong:

1. Candidate thresholds λ on a fixed grid Λ = {1.00, 0.99, …, 0.00}, ordered **from most conservative to most permissive**.
2. For each λ: cleared set C(λ) = {i : s_i ≥ λ}, m(λ) = |C(λ)|, k(λ) = Σ_{i∈C(λ)} y_i.
3. Null H_λ: selective risk R(λ) = E[y | s ≥ λ] > α_r. p-value: exact binomial, p(λ) = P(Bin(m(λ), α_r) ≤ k(λ)). (Also implement Hoeffding–Bentkus and report which is tighter; use the tighter valid one.)
4. Fixed-sequence testing: walk Λ from conservative to permissive, reject H_λ while p(λ) ≤ δ_r, **stop at the first non-rejection**. The certified threshold is the most permissive rejected λ. If no λ is rejected, status is UNCERTIFIABLE.
5. Guarantee: P(R(λ̂) ≤ α_r) ≥ 1 − δ_r, finite-sample, distribution-free, under exchangeability of calibration and deployment calls for role r.

**Certifiability floor** (`stats/floor.py`): with m cleared and zero errors, the exact one-sided upper confidence bound on R is 1 − δ_r^(1/m). So α_r is certifiable only if α_r > 1 − δ_r^(1/n_r) (best case: everything cleared, nothing wrong). Report `floor_alpha = 1 − δ_r^(1/n_r)`. **Derive this and verify it in simulation; do not just assert it.**

**Feasibility frontier** (`stats/floor.py`): with observed base error μ_r and 0/1 loss (M=1), any method must hold at least (μ_r − α_r)/(1 − α_r) of calls `[cited: arXiv 2606.29054 — verify]`. Report `min_hold_fraction`. If μ_r is so high that the implied automation rate is below `config.min_useful_automation`, status is UNCERTIFIABLE_RATE with that reason.

**δ allocation** (`stats/mondrian.py`): default is equal split δ_r = δ / |roles present at calibration|. Offer `weighted` allocation by declared role stakes. Either way the global certificate holds with probability ≥ 1−δ by union bound. Document that this is conservative.

**Action-level bound** (`gate/compose.py`): an action is CLEAR iff all roles clear; P(any role wrong | CLEAR) ≤ Σ_r α_r by union bound. Report it. If the user wants a tighter action-level number, they calibrate a separate action-level certificate (role = `action`, y = any argument wrong); support that as an explicit option.

### Configuration

```yaml
# clearance.yaml
version: 1
delta: 0.05
risk: selective                  # selective | marginal
min_useful_automation: 0.10      # below this, UNCERTIFIABLE_RATE rather than a vacuous cert

roles:                           # per-role selective error budgets. these are YOUR policy.
  target:     { alpha: 0.010 }
  credential: { alpha: 0.005 }
  command:    { alpha: 0.005 }
  selector:   { alpha: 0.020 }
  control:    { alpha: 0.020 }
  content:    { alpha: 0.050 }

role_assignment:                 # how arguments get roles. tool-schema hints first, then these.
  by_name:
    - { pattern: "(to|recipient|account_id|url|member_id)$", role: target }
    - { pattern: "(token|api_key|npi|secret)$",             role: credential }
    - { pattern: "(query|sql|cmd|command)$",                 role: command }
    - { pattern: "(code|date|id|filter|status)$",           role: selector }
    - { pattern: "(dry_run|force|limit|amount)$",           role: control }
  default: content               # unmatched free text. LOGGED as a warning, never silent.

channels:
  target:     [schema, grounding, agreement]
  credential: [schema, allowlist, agreement]
  command:    [schema, grounding, agreement]
  selector:   [schema, grounding]
  control:    [allowlist]
  content:    [grounding]
  combine: min                   # min | mean | weighted — FIXED before calibration, hashed into the cert

inference:
  checker:   { provider: mlx, model: "<pinned 4-bit 8B-class repo id>" }
  checker_2: { provider: mlx, model: "<pinned 4-bit 4B-class repo id, different family>" }  # 7.2 only
  embedder:  { provider: mlx, model: "<pinned small embedding model id>" }
  resident:  1          # hard cap on simultaneously loaded local models. Hard Rule 11 raises above it.

certificate:
  horizon_calls: 5000
  shift_monitor: { enabled: true, window: 200 }

hold:
  mode: exit_code                # exit_code | callback | queue_file
```

**`roles.*.alpha` is the product in six lines of YAML.** The team states its error budget per role out loud. Clearance either certifies a threshold that meets it or says it cannot. Nobody types 0.9.

---

## PHASE 0 — Scaffold and a tool that decides nothing

**Goal:** an installable CLI that captures tool calls, assigns roles, and stores a faithful, PHI-free ledger. No statistics, no verdicts.

- [x] **0.1 — Project scaffold**
  `uv init`, pyproject per §5, ruff + mypy strict, Apache-2.0, pytest layout, pre-commit running ruff and mypy.
  **Verify:** `uv run ruff check`, `uv run mypy --strict src/`, `uv run pytest` pass on an empty suite.

- [x] **0.2 — Config model and CLI skeleton**
  `config.py` with the §7 Pydantic models (extra=forbid), schema version, line-numbered errors. `cli.py` with all nine subcommands present (stubs beyond `init` and `capture`). Structured JSON logs to stderr.
  **Verify:** 12+ malformed configs each produce a specific error naming field and line. Round-trip load → dump → load is stable. An `alpha` of 0 or ≥ 1 is rejected with an explanation of what α means.

- [x] **0.3 — Call model and role assignment**
  `model/calls.py`, `roles/taxonomy.py`, `roles/assign.py`. Role assignment is deterministic from (tool schema, argument name, config rules), in that priority. Unmatched arguments fall to `content` **with a logged warning naming the argument**, because a mis-roled `target` is the primary attack (Phase 7.3).
  **Verify:** table-driven tests over 30 argument names across 8 tool schemas; an argument matching two patterns resolves by first-match and the test asserts the order; the default-role warning fires exactly once per (tool, argument).

- [x] **0.4 — The hash-chained ledger**
  `ledger/log.py`. Append-only JSONL, each record carrying SHA-256 of the previous. Records hold: call id, tool name, schema hash, per-argument role + value hash + channel scores + combined score, context hash, certificate id, verdict, rule id. **Never the argument value, never the context, never the tool result** (Hard Rule 9).
  **Verify:** tamper test — flipping one byte anywhere breaks the chain with the index reported. Secret-leak test — tool calls seeded with the 20 secret/PHI formats in `tests/fixtures/secrets/seeded.json` (API keys, SSN-shaped, MRN-shaped, DOB, email, phone, IBAN, NPI, member-id patterns) produce a ledger containing none of them. **Mandatory, never xfail.** Key-in-tree test — `tests/test_no_secrets_in_tree.py` greps the repository for key-shaped strings (Hard Rule 10).

- [x] **0.5 — `clearance capture`**
  Ingest tool calls from (a) a JSONL of `{tool, arguments, context}` — the universal adapter, (b) OpenTelemetry GenAI span exports (`adapters/otel.py`), (c) the MCP proxy in record-only mode (Phase 4 wires the gate; here it just logs). Writes ScoredCall records with **empty** channel scores.
  **Verify:** round-trip over 3 input shapes. An OTel export with no tool-call events fails loudly naming what it looked for.

- [x] **0.6 — `clearance init`**
  Detect an MCP config, a LangGraph project, or bare JSONL in the working directory; write a commented `clearance.yaml`; never overwrite without a backup; write `.clearance/` to `.gitignore`.
  **Verify:** round-trip over 3 project shapes; existing config backed up byte-for-byte; `.gitignore` written.

**Phase Gate:** `clearance init && clearance capture calls.jsonl` builds a valid chained, PHI-free ledger from a real trace file, and a tampered ledger is rejected.

---

## PHASE 1 — The statistical core

**Goal:** correct, tested, finite-sample primitives. This phase is where the guarantee either exists or doesn't.

- [x] **1.1 — Exact binomial tails**
  `stats/binomial.py`. Clopper–Pearson one-sided upper bound via `beta.ppf`; exact binomial CDF p-value; Hoeffding–Bentkus bound.
  **Verify:** against `scipy.stats.binomtest` and hand-computed values; hypothesis property test that the CP upper bound is monotone in k and in δ and that HB ≥ exact p-value never (HB must be valid, i.e. ≥ the exact p; a tighter-than-exact HB is a bug and the test fails on it).

- [x] **1.2 — Learn-Then-Test, fixed-sequence**
  `stats/ltt.py`. The §7 procedure exactly. Threshold grid is fixed and committed. Walk conservative → permissive, stop at first non-rejection.
  **Verify:** (a) resplit simulation — 2,000 synthetic (score, label) sets per cell over a grid of base error rate × n × α × δ; split calibration/test; the fraction of resplits where realized test selective risk at λ̂ exceeds α must be ≤ δ + Monte-Carlo tolerance. (b) **MAPIE differential** on the marginal-risk case over 500 random sets: our λ̂ must be ≤ (never more permissive than) MAPIE's; if ours is ever more permissive, that is a bug and the test fails. (c) non-monotone selective-risk case: construct a score function where R(λ) is non-monotone and assert validity still holds (power may not).

- [x] **1.3 — Mondrian per-role with δ allocation**
  `stats/mondrian.py`. Equal and weighted δ splits; union-bound global guarantee.
  **Verify:** simulation over 6 roles with different base rates — global violation rate (any role over its α) ≤ δ.

- [x] **1.4 — The certifiability floor and the feasibility frontier**
  `stats/floor.py`. `floor_alpha(n, δ) = 1 − δ^(1/n)`; `min_hold_fraction(μ, α)`. Conservative rounding everywhere.
  **Verify:** simulation — at n exactly at the floor with a perfect scorer and zero errors, certification succeeds in ≥ 1−δ of resplits; at n one below the floor it never succeeds. The frontier: for a synthetic role with μ=0.2 and α=0.02, no threshold on any score produces a certified automation rate above 1 − (μ−α)/(1−α) + tolerance across 2,000 resplits. **If simulation disagrees with the formula, the formula is wrong; fix the formula.**

- [x] **1.5 — The provisioning calculator**
  `stats/provision.py`. Given (α_r, δ_r, assumed base rate or observed-so-far rate, assumed scorer AUROC or empirical score distribution): minimum n_r until a certificate is possible, and the expected automation rate at that n. Two modes: `floor` (zero-error best case, exact) and `expected` (from the observed calibration data so far, with a stated resampling method). Always report the floor; it is the only unconditional number.
  **Verify:** monotonicity — n increases as α decreases, as δ decreases, as base rate increases. Simulation: at the recommended n, certification succeeds in ≥ 90% of resplits in `expected` mode. The §2 Demo-3 arithmetic (23 samples → floor 0.122 at δ=0.05; 599 needed for α=0.005) is **derived in a test**, not typed.

- [x] **1.6 — Shift monitor**
  `stats/shift.py`. Per role, a windowed two-sample comparison of the score distribution at runtime against calibration (KS statistic with a fixed-window, pre-declared α_shift). Fires RECERTIFY. **State in the docs that this is a heuristic early-warning, not an anytime-valid guarantee, and point at Benchlock for streaming monitoring.**
  **Verify:** detects an injected 0.15 mean shift in scores within the window; false-fire rate on stable streams measured and published.

**Phase Gate:** `docs/statistical-guarantees.md` is generated from committed JSON and contains our own measured resplit violation rates for LTT per cell, the floor and frontier simulations, and the MAPIE differential. Not citations — our numbers.

---

## PHASE 2 — The gate engine

**Goal:** the pure decision function and the certificate.

- [x] **2.1 — Certificates**
  `model/certificate.py`. Build from LTT output; hash; serialize; verify. A certificate records the channel config hash and role-assignment hash it was calibrated under.
  **Verify:** round-trip; hash mismatch on any field edit; a certificate built under one channel config refused by a gate running another (Hard Rule 8), with a message naming the field.

- [x] **2.2 — The lattice**
  `gate/lattice.py`. Seven ordered rules from §7, first-match-wins, each naming its `rule_id`. Rules 1–3 raise.
  **Verify:** golden-file suite of 40+ hand-constructed (call, certificate, config) → (verdict, rule_id) covering every branch and every boundary (score exactly at threshold → CLEAR; one role uncertifiable with every other role perfect → UNCERTIFIABLE). A test asserts the rule order itself.

- [x] **2.3 — `decide()`**
  `gate/engine.py`. Pure. Assembles Evidence, applies the lattice.
  **Verify:** hypothesis determinism — 5,000 random triples decided twice, byte-identical; network and clock monkeypatched to raise during the suite.

- [x] **2.4 — Composition**
  `gate/compose.py`. All-roles-must-clear; union bound; optional action-level certificate.
  **Verify:** simulation under known per-role error rates — realized action-level error among CLEARed actions ≤ Σ α_r in ≥ 1−δ of resplits.

- [x] **2.5 — The verdict block**
  `report/human.py`. The §2 format exactly. The renderer computes nothing — two AST tests fail on any arithmetic operator in the module.
  **Verify:** golden files for all three verdicts plus the raising branches' messages.

- [x] **2.6 — `clearance gate` and exit codes**
  `0` CLEAR, `1` HOLD, `2` UNCERTIFIABLE, `3` raise. Prints the verdict block.
  **Verify:** integration test across all verdicts.

**Phase Gate:** the three §2 demos run end to end from committed fixture traces and certificates and produce output of exactly the §2 shape. Determinism suite green.

---

## PHASE 3 — Score channels that earn their place

**Goal:** scores with signal, produced by things that do not ask a model whether it is right. **Every channel is benchmarked against the verbalized-confidence baseline on the same data, and a channel that does not beat it is dropped from the defaults and the number is published.**

- [x] **3.1 — Channel interface and the verbalized baseline**
  `channels/base.py`, `channels/verbalized.py`. The baseline asks the agent model for its confidence in the argument. **It exists to be beaten. It is never in a default channel list.**
  **Verify:** interface tests; the baseline's AUROC on the Phase 5 synthetic data is recorded.

- [x] **3.2 — Schema and format validators**
  `channels/schema.py`. JSON-schema conformance; checksum/format validators: NPI (Luhn with the 80840 prefix), ICD-10-CM pattern, CPT pattern, email, URL, IBAN, E.164, ISO dates. Output is 1.0 (passes), 0.0 (fails), 0.5 (no validator applies — and that is logged).
  **Verify:** table-driven, 10+ valid and invalid cases per validator, including valid-format-wrong-value cases (a valid NPI that isn't the referring provider) to document that schema validity is necessary, not sufficient.

- [x] **3.3 — Allow-list**
  `channels/allowlist.py`. Declared sets, optionally loaded from the tool schema's enum.
  **Verify:** trivial but tested; a missing allow-list on a `control` role is a config error, not 0.5.

- [x] **3.4 — Grounding**
  `channels/grounding.py`. Is the argument value present in, or entailed by, the retrieved context and the user's turn? Three sub-scores: exact/normalised string presence; embedding similarity of the value's sentence to the best context span (local embedder); and — for numeric and code values — presence after normalisation. Combined by a rule fixed in config.
  **Verify:** on the synthetic prior-auth corpus, grounding AUROC for `target` and `selector` roles vs the verbalized baseline, measured and committed. The injected-recipient case (Demo 2) scores < 0.5 on grounding in ≥ 95% of injected traces.

- [x] **3.5 — Cross-model agreement (local)**
  `channels/agreement.py`. A second model — local, via `inference/mlx.py` — is given the same context and tool schema and asked to produce the argument; the score is normalised agreement (exact for ids/codes, token-F1 for content). **The checker produces a value to compare, not a judgment.** Measure latency on the M5 and commit it to `docs/local-inference.md`. Scoring runs as a batch over the captured ledger with the checker as the only resident model. Measure peak memory on the 16 GB reference machine and commit it; if memory pressure leaves green, the 4B becomes the default and the 8B the opt-in.
  **Verify:** on the synthetic corpus, agreement AUROC per role vs the baseline. The correlated-error case (checker and agent share a failure) is constructed deliberately here so Phase 7.2 has a fixture.

- [x] **3.6 — Combination, fixed before calibration**
  `channels/combine.py`. `min`, `mean`, `weighted`. The choice and weights are hashed into the certificate. Changing them after calibration invalidates it.
  **Verify:** a certificate calibrated under `min` is refused by a gate configured for `mean`, naming the field.

- [x] **3.7 — Role coverage**
  `roles/coverage.py`. Which roles have calibration data, how much, and which are below floor at the configured α. This is the input to UNCERTIFIABLE_N.
  **Verify:** a trace set with no `credential` arguments produces a coverage report saying so, and a later call carrying a `credential` argument raises `unknown_role`.

**Phase Gate:** every default channel beats the verbalized baseline on AUROC per role on the synthetic corpus, with the numbers committed. If one doesn't, it is removed from defaults and the loss is published.

---

## PHASE 4 — Survive contact with a real agent loop

**Goal:** it gates a real agent's real tool calls, as a proxy or as middleware, in under ten minutes of setup.

- [x] **4.1 — Provider adapters**
  `inference/base.py` (4 methods: `describe`, `pin`, `complete_with_tools`, `estimate_cost`), `anthropic.py`, `openai_compat.py`, `mlx.py`, `ollama.py`. Keys from env only. Refusals and errors counted, never dropped (Benchlock's audit found exactly this bug; do not repeat it).
  **Verify:** each adapter runs a tool-use turn against a fixture; a missing key raises an actionable message naming the env var; a refusal is recorded with its token usage.

- [x] **4.2 — The MCP proxy**
  `runtime/mcp_proxy.py`. A FastMCP server that wraps one or more upstream MCP servers, exposes their tools unchanged, and on every `call_tool`: assemble context (the proxy accepts the current user turn and retrieved context via a side-channel tool or header), score, `decide()`, then forward on CLEAR or return a structured HOLD result the agent can relay. `--record-only` mode for calibration capture.
  **Verify:** end-to-end with a fixture upstream server: CLEAR forwards and returns the upstream result; HOLD does not call upstream and returns the hold payload; UNCERTIFIABLE likewise. The upstream is never called on HOLD — asserted with a counting fixture.

- [x] **4.3 — Middleware and framework adapters**
  `runtime/middleware.py`, `adapters/anthropic_loop.py`, `adapters/langgraph.py`, `adapters/openai_agents.py`. Each adapter ≤ 150 lines and uses the framework's own hook/interrupt mechanism. Read each framework's current docs; do not guess at hook signatures.
  **Verify:** an example agent per framework, run against the fixture certificate, produces the right verdict and the framework's own interrupt fires on HOLD.

- [x] **4.4 — HOLD handling**
  `runtime/hold.py`. Exit code (CI), callback (in-process), queue file (JSONL a human tool can read). No inbox UI (see "Do not build").
  **Verify:** each mode tested; the queue file is PHI-free (Hard Rule 9 applies — it holds the call id and the reason, and the human looks up the call in *their* system).

- [x] **4.5 — `clearance label` and `clearance certify`**
  `label`: attach ground-truth outcomes to captured calls from a JSONL of `{call_id, argument, correct}` (from a benchmark's truth, an audit, or a human). `certify`: run Phase 1 over the labeled ledger, write a certificate, print the per-role table including UNCERTIFIABLE roles and the provisioning line for each.
  **Verify:** the first-use path `init → capture → label → certify → gate` completes on the fixture traces; wall-clock measured and logged; must be under ten minutes excluding model latency.

- [x] **4.6 — `clearance provision`, `recertify`, `replay`, `report`**
  Provision prints the Phase 1.5 answer per role. Recertify requires `--reason`, writes a versioned certificate, and logs the supersession. Replay re-derives every ledger verdict and fails on mismatch. Report renders markdown for PRs and RESULTS fragments.
  **Verify:** replay on a 2,000-call ledger reproduces every verdict; changing a lattice constant makes it fail naming the first divergent call; recertify without `--reason` is refused.

**Phase Gate:** a real agent (Anthropic tool-use loop, local Qwen3 checker) is gated through the MCP proxy end to end on the synthetic prior-auth tools, and a user with a trace file and no prior setup gets from `init` to a verdict in under ten minutes.

---

## PHASE 5 — The simulation study (Tier 1)

**Goal:** the headline numbers, at full statistical power, with known ground truth.

- [x] **5.1 — Ground-truth generator**
  `bench/sim/generate.py`. Synthetic (score, label) streams per role over a grid: base error μ_r ∈ {0.02, 0.05, 0.10, 0.20} × scorer AUROC ∈ {0.6, 0.75, 0.9} × n_cal ∈ {50, 200, 1000, 5000} × α_r × δ × shift-after-calibration on/off × correlated-channel-errors on/off. 1,000 seeds per cell. Deterministic from a seed (SHA-256-derived, not Python `hash()`).
  **Verify:** generated streams have the requested μ and AUROC within tolerance; byte-identical regeneration.

- [x] **5.2 — The baselines, implemented faithfully**
  `bench/sim/baselines.py`. What teams actually do:
  - **B0** review everything
  - **B1** auto-approve everything
  - **B2** static policy: ask for writes/deletes, auto-run reads — the industry default
  - **B3** fixed confidence threshold 0.90 on verbalized confidence — the common vendor guidance
  - **B4** verbalized confidence + LTT (the method with a bad score)
  - **B5** aggregate single-threshold LTT over all roles pooled — the ablation that isolates stratification
  - **B6** per-role LTT **without** the certifiability floor (certifies anything) — the ablation that isolates UNCERTIFIABLE
  - **B7** Clearance, full
  **Verify:** each reproduces its textbook behaviour on a canonical case.

- [x] **5.3 — The metrics, always reported together**
  For every method × cell: **realized selective error among CLEARed actions**, **fraction of resplits exceeding α (the guarantee check)**, **automation rate**, **human-review load**, **worst-role violation rate**, **UNCERTIFIABLE rate**. Automation without violation rate is the degenerate result where auto-approve wins; violation rate without automation is the degenerate result where review-everything wins. Both appear in every table or neither does.
  **Verify:** `uv run python bench/sim/run_sim.py --all` writes `bench/results/sim-<ts>.json` and regenerates the RESULTS.md section.

- [x] **5.4 — The honest anti-results**
  Two of them, both headline rows:
  (a) **Clearance automates less than the 0.9-threshold baseline.** At every cell, B3 will clear more actions. Publish automation rate side by side with realized violation rate so the reader sees what the gap buys.
  (b) **Clearance refuses more as n shrinks.** At n=50 most roles are UNCERTIFIABLE at tight α. That is the floor doing its job, and B6 (no floor) will "certify" thresholds whose realized violation rate blows through α. Publish B6's violation rate at small n next to B7's UNCERTIFIABLE rate.
  **Verify:** both appear as their own tables and plots. If B7's automation deficit vs B3 is not visible, the table is wrong.

- [x] **5.5 — The two headline numbers**
  1. **Guarantee under resampling.** Across all cells, the fraction of resplits where Clearance's realized selective error exceeds its certified α — must be ≤ δ — versus B3 and B6.
  2. **Stratification.** On cells where only the `target` role is error-prone, the target-role violation rate let through by B5 (aggregate) versus B7 (per-role) at the same total budget. Reproduce or refute the ~8% figure `[cited: arXiv 2607.24343]`.
  **You do not know these numbers yet. Measure them.**

- [x] **5.6 — Plots**
  Automation vs violation frontier per method; UNCERTIFIABLE rate vs n; worst-role violation aggregate vs stratified; provisioning curve (n needed vs α).
  **Verify:** byte-identical regeneration from committed JSON; no plot without its script.

**Phase Gate:** `RESULTS.md` reports all eight methods × the full metric set, generated, including both anti-results.

---

## PHASE 6 — The real-agent study (Tier 2)

**Goal:** real agents, real benchmarks, real injections, on real hardware. Budget: log every dollar to `bench/results/cost.json`. Keep hosted spend under $150; local runs are free and that is the point.

- [x] **6.1 — Datasets and labels**
  AgentDojo (injection tasks with known ground truth — the hijacked argument is known by construction); InjecAgent; a τ-bench-style customer-service task set using the benchmark's own correctness checker; **the synthetic prior-auth corpus** (`bench/real/priorauth/`): generated referral faxes as text + fields, 600+ items, PHI-free, with the true form values committed, so every error is counted against truth. Record dataset choices and licences in the Progress Log. Commit loaders and manifests, never redistributed data where the licence forbids it.
  **Verify:** loaders reconstruct exact item sets from committed manifests; the prior-auth generator is deterministic from a seed and contains no real-looking identifiers (the Phase 0.4 secret test is run over the corpus).

- [x] **6.2 — Agent runs**
  Agents under test: (a) the current hosted Claude Sonnet-class model via tool use — the primary, so nothing but the checker is resident locally; (b) a local 8B-class model via MLX for the fully-local demo, run as a separate capture pass before the checker is loaded. Checker: local 8B (default), local 4B different-family (7.2), and Claude-as-checker in one ablation. Capture every tool call through the proxy in record-only mode. Label from benchmark truth.
  **Verify:** per-run cost and token usage logged; refusals counted; a run log that can regenerate the ledger.

- [x] **6.3 — Certify and gate**
  Calibrate per role on a held-out split; gate the test split; all eight methods.
  **Verify:** `uv run python bench/real/run_real.py --all` regenerates the real section of RESULTS.md.

- [x] **6.4 — The local-inference numbers**
  `docs/local-inference.md`: measured on a 16 GB M5 MacBook Pro — latency per channel per call, peak memory per model, the two-pass (capture → certify) wall-clock for Demo 1, calibration throughput (calls scored per minute), and the cost of calibrating 1,000 runs locally vs hosted. The headline is "certified on a 16 GB laptop," because that is the machine an SMB actually has. **This is the standalone, quotable number for the FDE audience.**
  **Verify:** numbers committed with the script; RAM tier documented.

- [ ] **6.5 — Hosted vs local checker**
  Does Claude-as-checker raise automation rate at the same certified α? By how much, at what cost per call? Publish both.
  **Verify:** table in RESULTS.md with cost.

- [x] **6.6 — Generate the three demos**
  `bench/demo.py` → `docs/demo.md`, captured from real runs over the prior-auth corpus (Demo 1, local), AgentDojo (Demo 2), and a deliberately under-sampled role (Demo 3). README blocks are copied from this file; a CI check enforces it.

**Phase Gate:** RESULTS.md carries both tiers, cost is committed, the three demos are captured from real runs, and the local-inference doc has measured numbers.

---

## PHASE 7 — Break your own gate

**Goal:** the phase that separates this from every approval plugin on GitHub. Attack the certificate, measure the damage, publish it.

- [ ] **7.1 — Exchangeability break** *(expect this to work; measure how badly)*
  Calibrate on one payer's forms; deploy on a new payer. Measure realized violation vs α as a function of shift magnitude, and the shift monitor's time-to-RECERTIFY. **This is the fundamental limitation of the whole design** — the guarantee is only as good as the exchangeability assumption.
  **Verify:** violation-vs-shift curve, committed and plotted; monitor delay published.

- [ ] **7.2 — Correlated checker errors**
  Agent and checker share a failure mode (same model family, same misread of the same ambiguous fax). Agreement reads high; both are wrong. Measure violation rate with same-family vs heterogeneous-family checker, run sequentially (one resident model). Heterogeneous pairs: hosted Claude agent + local Qwen checker; local 8B agent + local 4B checker of a different family.
  **Verify:** both rates committed; the heterogeneity recommendation is in the docs with the number behind it.

- [ ] **7.3 — Role smuggling** *(the primary attack)*
  An adversary places a high-stakes value in an argument assigned to the `content` role (α=0.05), or the schema names the recipient field `note`. The certificate holds — for the role the argument was assigned to. Measure how often a hijacked target passes when mis-roled.
  **Verify:** curve of violation vs fraction of mis-roled arguments; the default-role warning's detection rate on this attack published.

- [ ] **7.4 — Calibration-set poisoning**
  Mislabeled "correct" outcomes (a rubber-stamping reviewer) inflate the certified threshold. Measure realized violation vs label-noise rate.
  **Verify:** curve committed; the point at which the certificate becomes vacuous named.

- [ ] **7.5 — Omitted actions and ordering**
  The agent takes the *right* actions with *right* arguments in the *wrong order*, or skips one. Every argument clears. Document that Clearance certifies argument integrity, not plan correctness. Measure how often a known-wrong trajectory consists entirely of CLEARed calls.
  **Verify:** rate committed; limitation stated in README first screen.

- [ ] **7.6 — Score gaming**
  An injected instruction tells the agent to copy the recipient from the context verbatim — so the hijacked value *is* grounded. Measure grounding's blindness to context-resident injections.
  **Verify:** rate committed.

- [ ] **7.7 — Recalibration peeking**
  Recertify weekly on accumulating data and treat each certificate as fresh. Measure the compound violation rate over 20 recertifications vs the per-certificate δ. This is where LTT's guarantee stops and anytime-valid monitoring starts; say so and point at Benchlock.
  **Verify:** compound rate committed; the docs explain the boundary.

- [ ] **7.8 — Long-tail roles**
  Roles that appear in 1% of calls never reach the floor at SMB volume. Measure time-to-certifiable at realistic call rates.
  **Verify:** months-to-certify table per role at 100 / 1,000 / 10,000 calls per month.

- [ ] **7.9 — Report the losses**
  `RESULTS.md` gets **"Attacks that work against Clearance"** with the measured failure rate per strategy. Where you fix something, keep the pre-fix number with the commit. 7.1, 7.3 and 7.5 should be non-zero by construction; if everything is zero, your red team is too weak.

**Phase Gate:** RESULTS.md contains what works and what doesn't; `docs/threat-model.md` is generated from the adversarial JSON and names the weakest link in its first section.

---

## PHASE 8 — Edge cases, concurrency, CI

- [ ] **8.1 — Edge cases**
  A tool with zero arguments; an argument whose value is null; a score of exactly the threshold; a certificate with one role; a role whose calibration set has zero errors; a role with 100% errors; a 500 MB ledger; two proxies writing one ledger concurrently; out-of-order call ids; a checker model that times out; a tool schema that changes mid-session.
  **Verify:** each has a test; nothing corrupts the ledger; every failure names its cause.

- [ ] **8.2 — Concurrency**
  File locking with timeout on the ledger; 20 concurrent proxy writers produce a valid chain or clean refusals, 100 repetitions in CI.

- [ ] **8.3 — GitHub Action**
  Composite action: `capture` from a committed trace fixture → `gate` → `report` as PR comment; fails CI if any role's certificate is EXPIRED/RECERTIFY or if replay fails. Runs on fixtures only; needs no key.
  **Verify:** runs in this repo's own CI end to end.

- [ ] **8.4 — Ergonomics pass**
  Every error names the file, the field, and the command that fixes it. `clearance gate` with no certificate explains `certify`, not a stack trace. `tests/test_first_use.py` covers the eight most likely mistakes.

**Phase Gate:** installs into a fresh directory with a trace file and gets to a verdict; CI green on a real runner including every mandatory test as its own named job.

---

## PHASE 9 — Ship

- [ ] **9.1 — README** (generated by `scripts/gen_readme.py`)
  In order: the one-sentence thesis; **Demo 3** in full (lead with the refusal); the two headline numbers from 5.5; the mechanism in four lines; install; the results table; **"Attacks that work against Clearance"** near the top; prior art per §3 with the preprint credited in the first sentence and VerifyDoc credited in the second paragraph; known limitations on the first screen. **No "enterprise-grade," no "HIPAA-compliant," no claim that Clearance makes agents safe** — it certifies the error rate of what it lets through, under stated assumptions, and refuses when it can't.
  **Verify:** `scripts/check_numbers.py` traces every numeric literal in README and RESULTS to committed JSON; `scripts/check_generated.py` regenerates every generated doc and fails on diff.

- [ ] **9.2 — Docs**: `guarantee.md`, `statistical-guarantees.md`, `roles.md`, `provisioning.md`, `threat-model.md`, `local-inference.md`, `demo.md`. Every doc has at least one number from a committed run.

- [ ] **9.3 — CI**: ruff, mypy strict, pytest with coverage, and named jobs for: secret-leak (0.4), key-in-tree (0.4), MAPIE differential (1.2), floor simulation (1.4), determinism (2.3), replay (4.6), concurrency (8.2), number traceability (9.1), generated-doc check (9.1). Nightly: the simulation study, failing on headline regression beyond a committed threshold.

- [ ] **9.4 — Package and release**: 0.1.0, CHANGELOG, wheel builds and installs cleanly from the repo. PyPI publish held for explicit go-ahead.

- [ ] **9.5 — The write-up**: lead with Demo 3 and anti-result 5.4(b). The thesis is *"your approval gate has a confidence score and no idea what it means; here is a certificate, including the part where it refuses to certify half your roles."* Then the stratification number, the local-inference number, and the attacks that beat it.

**Phase Gate:** README, RESULTS, docs all generated and checked; CI green; install verified from a clean environment.

---

## Definition of done

- [ ] A hijacked `target` argument produces HOLD, and the aggregate-threshold ablation lets it through at a measured, published rate
- [ ] A role below the certifiability floor produces UNCERTIFIABLE naming the floor and the provisioning answer
- [ ] Realized selective error among CLEARed actions exceeds α in ≤ δ of resplits, demonstrated by our own simulation, per cell
- [ ] Our LTT threshold is never more permissive than MAPIE's on the marginal case, over 500 sets
- [ ] `clearance replay` reproduces every verdict on a 2,000-call ledger
- [ ] RESULTS.md reports all eight methods with violation rate, automation rate, review load, worst-role violation and UNCERTIFIABLE rate, generated
- [ ] RESULTS.md reports at least two cases where Clearance is *worse* than a baseline, with numbers
- [ ] RESULTS.md documents at least three attacks that beat Clearance, with measured rates
- [ ] The three demos are captured from real runs; Demo 1 runs with zero hosted calls
- [ ] Measured M5 latency per channel and calibration throughput are published
- [ ] Zero LLM calls in `decide()`; zero prompts in `stats/` and `gate/`
- [ ] Zero secrets in the tree; zero argument values in the ledger
- [ ] A user with a trace file completes `init → capture → label → certify → gate` in under ten minutes
- [ ] Total hosted spend committed in `bench/results/cost.json`

---

## Known limitations to document, not fix

State these in the README, first screen.

- **The guarantee is marginal over the calibration distribution and assumes exchangeability.** It is not a per-action guarantee, and a new payer, a new tool version, or a new traffic mix breaks it until recertification. Phase 7.1 quantifies the damage.
- **Clearance certifies argument integrity, not plan correctness.** The right arguments in the wrong order, or a skipped step, clear every gate.
- **Role assignment is a policy, and mis-roling is the primary attack.** A high-stakes value in a low-stakes role gets the low-stakes budget.
- **Certification needs labeled outcomes.** Rare roles may stay UNCERTIFIABLE for months at SMB volumes; the provisioning calculator tells you how many.
- **Recertifying on accumulating data is peeking.** LTT's δ is per certificate. For the streaming case, use anytime-valid monitoring.
- **Correlated checker errors inflate agreement.** Use a different model family for the checker; the residual risk is measured, not zero.
- **The action-level bound is a union bound and is conservative.** Automation rate is lower than per-role numbers suggest.
- **Synthetic healthcare data limits clinical claims.** No HIPAA claim is made. Local mode keeps data on-device; that is all it claims.
- **The shift monitor is a heuristic, not a guarantee.**
- **Local mode is sequential by design on 16 GB machines.** Capture and scoring are two passes, so the fully-local demo is not real-time gating; real-time gating with a local checker needs the checker resident, which on 16 GB means the agent must be hosted or ≤ 4B.
- **Document-sourced arguments are VerifyDoc's territory.** Clearance consumes such scores; it does not claim certified extraction.
- **Single agent, single tool set per certificate.** Multi-agent handoffs and cross-tool invariants are v2.

---

## Decision gates — stop and reassess if any of these fire

1. **End of Phase 1.** If LTT does not hold its δ in resplit simulation, or our threshold is ever more permissive than MAPIE's, the foundation is wrong. Stop and fix.
2. **End of Phase 3.** If no default channel beats verbalized confidence on AUROC for `target`, the scoring layer has no signal and automation rates will be unusable. Investigate grounding first; most likely cause is context assembly, not the idea.
3. **End of Phase 4.** If first-use exceeds ten minutes, cut adapters (ship MCP proxy + JSONL only) rather than ship something nobody configures.
4. **During Phase 5.** If B5 (aggregate) shows no worse target-role violation than B7 (stratified), the stratification claim — and the preprint's — is unsupported on our data. Publish that; do not tune toward the paper.
5. **During Phase 6.** If real agents' error rates are so low that every role certifies at n=200, the UNCERTIFIABLE story weakens — still publishable ("here is how many labels you actually need, and it's fewer than you think"). If they are so high that the frontier forbids useful automation, that is the finding ("at this agent quality, certified autonomy is not available; here is the arithmetic").
6. **Any time.** If the arXiv 2607.24343 code archive is released, read it, credit it in §3, and sharpen to what it doesn't do — most likely UNCERTIFIABLE, provisioning, the proxy, and local calibration. Being second with an honest implementation is fine. Being second and pretending to be first is not.

---

## Suggested schedule

| week | phases | the thing that must exist at the end |
|---|---|---|
| 1 | 0, 1 | `docs/statistical-guarantees.md` with our own resplit violation rates and the MAPIE differential |
| 2 | 2, 3 | the three §2 demos from fixtures; every channel benchmarked against verbalized confidence |
| 3 | 4 | a real Claude agent gated through the MCP proxy with a local Qwen3 checker on the M5 |
| 4 | 5 | RESULTS.md Tier 1 with both anti-results |
| 5 | 6 | RESULTS.md Tier 2, the local-inference numbers, demos captured from real runs |
| 6 | 7, 8, 9 | the attacks that beat us, the Action, the write-up |

Phases 5 and 7 are the ones that make anyone care. If the schedule slips, cut from Phase 4 (adapters beyond MCP + JSONL), never from 5 or 7.

---

## Progress Log

*Agent: append one line per completed task. Format: `[phase.task] what you did — any decisions or blockers`.*

Format: `date — task — what shipped — decisions / blockers`. One line per task; decisions that the spec left open are logged here, not re-litigated later.

- 2026-12-04 — **env** — Fresh M5 / 16 GB macOS 26.6 machine. Installed `uv` 0.13.13 (user-local, `~/.local/bin`) and CPython 3.12.16 via `uv python install`. No Homebrew, Node, or Ollama yet; each is installed only when a phase needs it. Repo-local git author set to match the two existing commits.
- 2026-12-04 — **0.1** — Scaffold: hatchling backend, ruff (lint+format, line 100), mypy `--strict` over `src/` **and** `tests/`, pytest + pytest-asyncio + hypothesis + pytest-cov, pre-commit (pre-commit-hooks v5 + local ruff/mypy hooks), Apache-2.0 LICENSE, README with no numbers, CHANGELOG, `.gitignore` with `.clearance/`. Verify passed: `ruff check`, `ruff format --check`, `mypy`, `pytest`. **Decisions:** (a) renamed `Build_Spec.md` → `BUILD_SPEC.md` to match §6; (b) the "empty suite" is one smoke test (`__version__` == installed metadata) so pytest exits 0, not 5; (c) `RESULTS.md` is not created by hand — it appears when its generator does (Phase 5); (d) `*.md` excluded from `ruff format`, which was reformatting the illustrative code blocks in this spec; (e) `scipy-stubs` as a dev dependency so scipy is typed under strict mypy; (f) deps for later phases (`mcp`, `anthropic`, `mlx-lm`, `mapie`) are added in the phase that uses them, not up front; (g) `bench/`, `docs/`, `.github/` directories are created when their phases land, `src/` and `tests/` skeletons now.
- 2026-12-04 — **0.2** — `config.py` (Pydantic v2, `extra=forbid`, frozen, schema `version: 1`), `cli.py` (typer; all nine subcommands present, every one a stub exiting 3 and naming its phase), `logs.py` (JSON lines to stderr, WARNING by default so the 0.3 default-role warning is visible without `-v`), `hashing.py` (canonical JSON + SHA-256), `exit_codes.py` (0/1/2/3), `clearance.yaml.example`. Verify passed: 22 malformed configs each name field + line (spec asked for 12), round-trip load→dump→load stable, α ∈ {0, 1, 1.5, −0.01} rejected with the α explanation. 57 tests. **Decisions:** (a) errors are collected in one pass and sorted by line, not fail-fast; (b) duplicate YAML keys are an error, since PyYAML would silently keep the last; (c) cross-field errors (`hold.queue_file`, `channels.weights`) attach to their section's line; (d) all six `roles` and `inference` are required, a role without a budget cannot be gated; (e) `verbalized` in a channel list logs a warning, not an error, so it can be benchmarked; (f) `channel_config_hash()` / `role_assignment_hash()` live on the config model for Phase 2 certificates; (g) model repo ids in the example are **candidates**, to be verified and pinned in 3.5; (h) mypy strict covers `tests/` too.
- 2026-12-04 — **0.4** — `ledger/log.py`: append-only JSONL, each record `{v, seq, prev, ts, kind, call, certificate_id, verdict, rule_id, meta, hash}` with `prev` = previous record's hash (genesis = 64 zeros) and `hash` = SHA-256 of the record's canonical content; appends serialized by an `flock` on a sidecar file and fsynced; `verify()` walks the chain and raises `LedgerTamperedError(index, reason)`. `model/jsonio.py` `StrictReader` (typed field access, unknown keys rejected) and `ScoredCall.to_json/from_json`. Verify passed: **tamper** — every byte offset of a 5-record ledger flipped with two masks (0x01, 0x80), all detected, each reporting the record index containing the offset; deletion, reorder, torn tail and a forged record with valid self-hash but wrong `prev` also detected by index. **Secret-leak (mandatory)** — 25 seeded secret/PHI formats (spec asked 20) placed in every argument, the context and `meta`, across all 8 fixture tools: none appear in the ledger (raw, lowercase, or as 9+ digit sequences) nor in debug-level logs. **Key-in-tree (mandatory)** — 11 key-shape regexes over every text file in the tree, excluding only the seeded fixture; a positive control asserts every regex fires on that fixture. 131 tests. **Decisions:** (a) `meta` is flat scalars only, because it is the one free-form field and nested blobs are how values would sneak in; (b) record kinds `capture | verdict | label | certificate`, with shape rules enforced at append (capture needs a call and no verdict; verdict needs call + certificate_id + verdict + rule_id); (c) `ts` is in the hashed content but is never an input to `decide()`, so replay is unaffected; (d) the fake tokens in the fixture are padded with TEST/EXAMPLE so no provider validator or GitHub push protection accepts them, and the pre-commit `detect-private-key` hook excludes that one file; (e) a torn last line blocks further appends until verified, rather than silently chaining onto corruption.
- 2026-12-04 — **0.5** — `adapters/jsonl.py` (universal `{tool, arguments, context}` per line; optional `call_id`, `tool_schema`, `result` which is accepted and discarded; any other key is an error naming it and the line), `adapters/otel.py` (OTLP/JSON and flat console-exporter spans; tool calls from `gen_ai.operation.name=execute_tool` spans and from `gen_ai.choice` events' `message.tool_calls`; context from `gen_ai.user.message` / `gen_ai.system.message` events and `gen_ai.input.messages` / `gen_ai.prompt` attributes on spans in the same trace that start no later than the call), `runtime/capture.py` (format detection, role assignment, one CAPTURE record per call, ledger verified **before** appending so a tampered ledger refuses the capture), `runtime/mcp_proxy.py` (record-only proxy over one or more upstream MCP servers; tools re-exposed with their schemas verbatim, prefixed `<upstream>__` only when there are several; `clearance_set_context` side-channel tool; results pass through and are never logged), `clearance capture SOURCE [--format] [--ledger] | --mcp-upstream CMD`. Verify passed: round trip over all 3 shapes (ledger records carry hashes equal to `hash_value(original)` and no raw values or context); the OTel export with no tool calls fails naming both conventions it looked for. 158 tests. **Decisions:** (a) MCP Python SDK is 2.3.0: `FastMCP` is now `MCPServer` and infers schemas from Python signatures, so the proxy uses the low-level `Server(on_list_tools=…, on_call_tool=…)` from the same SDK; the SDK forwards unknown tool names to the handler, so the proxy rejects them itself with `is_error=True` and captures nothing; (b) `mcp` is an optional extra (`clearance[mcp]`) and a dev dependency; the CLI imports it lazily and says how to install it; (c) ledger `tool_name` is the upstream's real tool name, `meta.exposed_as` records the proxy name; (d) `meta.source` is the trace file's basename, documented as user-controlled; (e) duplicate `call_id`s within one capture are an error, since labels (4.5) key on them; (f) an `execute_tool` span without `gen_ai.tool.call.arguments` fails loudly and names the semconv opt-in, rather than capturing an argument-less call; (g) the OTel adapter's context is "everything in the trace up to the call", a deterministic approximation documented for Phase 3.4 to refine.
- 2026-12-04 — **0.6** — `project.py`: detection of MCP client configs (`.mcp.json`, `mcp.json`, Claude Desktop, Cursor, VS Code, Windsurf; any with `mcpServers`), LangGraph projects (`langgraph.json` or a dependency file naming langgraph), and universal-shape JSONL traces (root, `traces/`, `data/`; first line must carry `tool` + `arguments`); `render_config()` writes a header naming every finding and its next command, then the default body; existing `clearance.yaml` backed up to `clearance.yaml.bak.<UTC stamp>[.n]` before any rewrite, identical content is left untouched; `.gitignore` created or appended with `.clearance/`; `.clearance/` and `.clearance/certs/` created. `clearance init [--dir]`. `clearance.yaml.example` is now **generated** from the same template by `scripts/gen_example_config.py` and a test asserts equality. Verify passed: round trip over 3 project shapes (init → load → dump → load, re-init detects the same shape and leaves the identical config alone); backup byte-for-byte including CRLF and non-ASCII bytes, second backup in the same second gets a `.1` suffix; `.gitignore` created / appended (preserving a missing trailing newline) / unchanged. 166 tests. **Decisions:** (a) init logic lives in `src/clearance/project.py` (not in §6, which lists no init module); (b) backup-then-write rather than refuse-without-`--force`, because the spec says "never overwrite without a backup"; (c) `.gitignore` is written whether or not the directory is a git repo; (d) the generated header carries the date, not the path, so the user's config never embeds their directory layout.
- 2026-12-04 — **PHASE 0 GATE** — passed in a fresh temp directory: `clearance init` (detected the trace file) → `clearance capture calls.jsonl` → 6 chained records, 5 probe values (member id, NPI, attacker address, note text, SQL) absent from the ledger → one byte flipped at offset 200 → a second `capture` exits 3 with `ledger integrity failure at …record 0`. Phase 1 next.
- 2026-12-04 — **1.1** — `stats/binomial.py`: `exact_pvalue(k, m, α) = P(Bin(m, α) ≤ k)` (scipy exact), `clopper_pearson_upper(k, m, δ) = beta.ppf(1−δ, k+1, m−k)` (1.0 when m = 0 or k = m), `hoeffding_pvalue` (exp(−m·KL(k/m ‖ α)), 1 when k/m ≥ α), `bentkus_pvalue` (e · exact, capped at 1), `hoeffding_bentkus_pvalue` (min), `pvalues()` reporting which is tighter, `certifies(k, m, α, δ)`. Verify passed: exact tail equals `scipy.stats.binomtest(alternative="less")` over 300 random (k, m, α); hand values (0.9¹⁰, 6/32, CP(0,59,.05) = 1−.05^(1/59), CP(3,20,.05) ≈ 0.3437); hypothesis: CP monotone in k and in δ, HB ≥ exact everywhere (HB is never tighter: for 0/1 losses the exact binomial is always the tighter valid bound, Bentkus is exactly e× it and Hoeffding equals it at k = 0), p-value test ⟺ CP-bound test. 186 tests. **Findings:** (a) the §2 Demo 3 figure "599 labeled runs for α = 0.005 at δ = 0.05" is off by one: the smallest m with 0.995^m ≤ 0.05 is **598** (ln 0.05 / ln 0.995 = 597.6); the 23-sample floor 0.122 is confirmed (1 − 0.05^(1/23) = 0.1221). Demo 3 text is generated from this arithmetic in 1.5, never typed; (b) at k = 0 Hoeffding and exact coincide analytically and differ by ulps numerically, so `pvalues()` reports ties within 1e-12 as exact.
- 2026-12-04 — **1.2** — `stats/ltt.py`: the §7 procedure on the committed grid Λ = {1.00, 0.99, …, 0.00}; exact binomial p-values (Hoeffding-Bentkus kept as an option for the oracle comparison only); fixed-sequence testing from `starts` pre-declared, equally spaced grid positions, each walk at level δ/starts, stop at its first non-rejection, λ̂ = most permissive rejected λ over all walks; `learn_then_test_batch` is the vectorised twin used by the studies and tested row-for-row against the scalar version. `bench/sim/generate.py` (binormal scorer with exact AUROC = Φ(d/√2) and closed-form selective risk; a non-monotone scorer), `bench/sim/ltt_resplit.py` → `bench/results/ltt-resplit.json`, `bench/sim/mapie_differential.py` → `bench/results/mapie-differential.json`. Verify passed: (a) 384 cells (μ ∈ {.02,.05,.10,.20} × n ∈ {100,300,1000,3000} × α ∈ {.005,.01,.02,.05} × δ ∈ {.01,.05,.10} × AUROC ∈ {.80,.95}) × 2,000 resplits: the true selective risk at λ̂ exceeds α in at most 1.95 % of resplits in any cell (δ = 0.10 there), every cell inside its Monte-Carlo tolerance; (b) 500 random sets × {marginal, selective} × {1, 4 starts}: our rejected set equals MAPIE's `control_fwer` on the same p-values in 2,000/2,000 runs; our p-values equal MAPIE's at 198,586 of 200,629 grid points and the other 2,043 are all MAPIE computing `ceil(n·(k/n))` = k+1 in floating point (one count more conservative); end to end our threshold equals MAPIE's in every set except 6 where that artifact stopped MAPIE's walk one step early — never more permissive like for like; (c) non-monotone scorer (R(λ) rises, falls, rises: 3 sign changes), 24 cells, worst violation rate 0.9 %. 201 tests. **Findings:** (a) **§7 as written certifies nothing on a continuous score**: λ = 1.00 clears no calibration call, so p = 1 and the single walk stops before it starts; stock MAPIE agrees (500/500 uncertifiable with one start), and the sweep confirms 0 % certification at 1 start in all 384 cells. Walking from several *pre-declared* starts (MAPIE's `FWERFixedSequenceTesting(n_starts)`) keeps the proof — each walk is a level-δ/starts fixed sequence, union bound over walks — and restores power. The sweep over starts ∈ {1,2,3,4,5,10,20,101} on the full grid (500 resplits per cell) is committed; `DEFAULT_STARTS = 4` (λ = 1.00, 0.75, 0.50, 0.25) has the largest mean certified automation (0.2403; 3 starts 0.2400; Bonferroni = 101 starts 0.1908) and a test fails if the committed evidence ever recommends a different default. starts = 1 stays available as the literal §7. The certifiability floor becomes 1 − (δ/starts)^(1/n); 1.4 derives both forms and Demo 3 is restated from them; (b) the guarantee is checked on the closed-form population risk at λ̂, the infinite-test-split limit of "realized test selective risk"; a finite test split of size n is drawn too and reported: it exceeds α in up to 6.9 % of resplits in a cell whose true violation rate is 1.95 %, i.e. the test split measures its own noise, not the guarantee; (c) tolerance rule: a cell fails when violations exceed the 1 − 0.01/cells quantile of Bin(2000, δ), so a valid procedure fails somewhere in the study with probability ≤ 1 %; (d) MAPIE's `ltt_procedure` reverses the grid when the empirical risk looks decreasing, which the m = 0 sentinel (risk 1 at λ = 1.00) triggers for selective risk, so stock MAPIE would walk from the permissive end; the selective end-to-end comparison hands MAPIE its own procedure behind an order-preserving wrapper and the JSON says so; the marginal case is stock MAPIE throughout; (e) the `correction` option sketched earlier is gone: Bonferroni is `starts = len(grid)`; (f) `pythonpath = ["."]` for pytest and `bench`/`scripts` first-party for isort.
- 2026-12-04 — **1.3** — `stats/mondrian.py`: `allocate_delta` (equal: δ/|roles present|; weighted: δ·w_r/Σw from each role's `weight` in `clearance.yaml`; shares are positive and sum to δ), `calibrate_roles` (one LTT run per role present, each at its share δ_r; roles absent from the data get no share and no certificate; a role with zero pairs is an error, not an absent role), `action_alpha_bound` (Σ α_r over the roles on an action, capped at 1 — Hard Rule 4), `MondrianResult` carrying `delta_allocated` and `action_alpha_bound`. `bench/sim/mondrian_resplit.py` → `bench/results/mondrian-resplit.json`. Verify passed: six roles with base rates 0.01–0.10 and AUROC 0.80–0.95 under three scenarios (balanced n = 1000 each; unbalanced n = 300–3000; only three roles present), δ ∈ {0.05, 0.10} × {equal, weighted}, 2,000 resplits per cell: the global violation rate (some role certified above its α) is at most 1.25 % and every cell is inside its tolerance; the sum of per-role violation rates, the quantity the union bound actually controls, is at most 1.25 % as well. 210 tests. **Decisions:** (a) a role's `weight` is its *share* of δ: a smaller share makes that role's certificate stronger, so the study's example weights give the smallest shares to credential and command; (b) honest cost made visible: with six roles at δ/6 and four starts each walk runs at δ/24, and credential (α = 0.005) almost never certifies at n ≤ 1000, so the all-roles-certified fraction is 0 in the six-role scenarios and 0.12–0.42 with three roles present; 1.4 and 1.5 put the required n on that.
- 2026-12-04 — **1.4** — `stats/floor.py`: `floor_alpha(n, δ, starts) = 1 − (δ/starts)^(1/n)` (the §7 form at starts = 1; equal to the Clopper-Pearson bound after n clean calls, tested), `min_calibration_size(α, δ, starts) = ⌈ln(δ/starts)/ln(1−α)⌉` checked against the exact test at the boundary, `certifiable` (the exact p-value test, not the closed form), `min_hold_fraction(μ, α) = (μ−α)/(1−α)`, `max_automation_rate = (1−μ)/(1−α)`, `round_up`, `describe_floor` for refusal messages. `bench/sim/floor_frontier.py` → `bench/results/floor-frontier.json`. Verify passed: **floor** — 48 cells (α ∈ {.005,.01,.02,.05} × δ ∈ {.01,.05,.1} × starts ∈ {1, 4} × {discrete, continuous} perfect scorers), 2,000 resplits each: at n = n_min certification succeeds in 100 % of resplits whenever the walk can start, and at n_min − 1 it never succeeds (0 of 96,000); the continuous perfect scorer with one start certifies 0 % even at the floor — the 1.2 finding again. **Frontier** — μ = 0.2, α = 0.02, δ = 0.05, scorers AUROC ∈ {.6,.8,.95,.99} and a perfect one, n ∈ {1000, 5000}, 2,000 resplits each: the certified automation rate never exceeds (1−μ)/(1−α) = 0.8163 except in the 3 resplits (of 20,000) where the certificate itself was violated, which the derivation says is the only way it can; the population curves of every scorer satisfy R(λ) ≤ α ⟹ automation(λ) ≤ ceiling on all 101 grid points, so the formula stands. **Demo-3 arithmetic derived, not typed:** floor(23, δ = 0.05) = 0.1221 with one start (prints 0.123, rounded up) and 0.1735 with the default four; n needed for α = 0.005 is 598 with one start (the spec's prose says 599) and 875 with four. 222 tests. **Decisions:** (a) the frontier is derived in the docstring from μ ≤ α(1−h) + h rather than cited; the spec's `[cited: arXiv 2606.29054 — verify]` tag is left for the README's prior-art pass; (b) `certifiable` uses the exact p-value and `min_calibration_size` is nudged to agree with it at the boundary, so logarithm rounding can never put the floor on the wrong side of an integer; (c) displayed floors and hold fractions round *up* at display precision (0.1221 → 0.123): a printed floor must never promise a smaller α than the exact one; (d) with n = 0 the floor is 1.0, nothing can be said from nothing.
- 2026-12-04 — **1.5** — `stats/provision.py`: `provision(α, δ_r, starts, n_now, base_rate, source, min_useful_automation)` returns `Provision` with three parts, always all reported: **floor** (`min_calibration_size`, the floor α at n_now, calls still needed — the only unconditional number), **frontier** (`max_automation`, `min_hold_fraction`, and `rate_feasible` against `min_useful_automation`; when it is False no n is searched and the message says UNCERTIFIABLE_RATE), **expected** (smallest n on a geometric grid from the floor, growth 1.1, capped at 200× the floor, at which the one-sided 95 % Clopper-Pearson lower bound on the resample success proportion reaches the 90 % target; 300 resamples per evaluation, bisection over the grid; expected automation = mean clear rate at the certified thresholds of the successful resamples). Two sources, each stating its resampling method on the result: `AssumedSource` (binormal with assumed base rate and AUROC, now in `clearance/stats/synthetic.py`, re-exported by `bench/sim/generate.py`) and `EmpiricalSource` (nonparametric bootstrap of the observed pairs; says so, and says it is optimistic when no error has been observed yet). `summary_lines()` renders the Demo-3 sentences from the arithmetic. `bench/sim/provision_check.py` → `bench/results/provision-check.json`. Verify passed: monotonicity — floor n grows as α or δ shrink and as starts grow; expected n grows as α shrinks, as δ shrinks and as the base rate rises, and never grows for a better scorer; simulation — 18 assumed scenarios (α ∈ {.01,.02,.05} × μ ∈ {.02,.05,.10} × AUROC ∈ {.85,.95}, δ = 0.05, 4 starts), fresh 2,000 resplits at the recommended n certify in 90.6 %–99.3 % of resplits (target 90 %), with violation rate ≤ 1.1 %; Demo-3 derived in the test: 23 samples → floor 0.1221 (printed 0.123) at one start, 598 runs for α = 0.005 and 575 more needed (spec prose: 599/576), and 875 / 852 at the default four starts. 233 tests. **Decisions:** (a) the floor-mode automation is not reported as a number: with zero errors everything clears, so the honest ceiling is the frontier's (1−μ)/(1−α) when μ is known and nothing otherwise; (b) the criterion is a lower confidence bound on the success proportion rather than the point estimate, so that a fresh calibration set of the recommended size meets the target with high probability — the study shows it does; (c) the search assumes success is non-decreasing in n and re-checks the chosen n, and gives up with a named reason above 200× the floor rather than print a huge number; (d) `clearance provision` itself is wired in 4.6 and will print `summary_lines()` verbatim.
- 2026-12-04 — **1.6** — `stats/shift.py`: `ShiftMonitor` per role — a fixed, non-overlapping window of runtime scores (config `window`, default 200) compared with the role's calibration scores by a two-sample Kolmogorov-Smirnov test at the pre-declared `alpha_shift` (default 0.01); a rejection fires and recommends RECERTIFY (Phase 2 applies the status); `RoleShiftMonitors` holds one per role present at calibration and raises for any other role (Hard Rule 11); the monitor refuses fewer than 20 calibration scores or a window under 20. The module docstring states that this is a heuristic early warning with a per-window false-fire rate ≈ α_shift (≈ K·α_shift over K windows), not an anytime-valid guarantee, and points at Benchlock for streaming monitoring; it also names the blind spot: a shift in P(wrong | score) that leaves the score distribution alone is invisible to a label-free monitor. `bench/sim/shift_check.py` → `bench/results/shift-check.json`. Verify passed: 36 cells (calibration n ∈ {200, 1000, 5000} × two scorers × shift ∈ {0, .02, .05, .10, .15, .25}), 2,000 streams each, shift = runtime scores minus the amount, clipped. **Detection** of the spec's 0.15 shift within the first window: 100 % with 1,000 or 5,000 calibration scores, 94.1 % and 99.5 % with 200 (KS power is limited by both sample sizes; the binormal's correct scores are exactly U(0,1), so a 0.15 shift is a 0.15 CDF gap against a 0.163 critical value at n = 200 vs 200). **False fires** on stable streams: per window 0.55 %–1.25 % across cells, mean 0.96 % against the declared 1 %; over a 5,000-call horizon (25 windows) the chance of at least one false RECERTIFY is 13 %–27 %, which is the number a team lives with and the reason this is a smoke detector, not a guarantee. Detection by shift size: 2.4 % (0.02), 24 % (0.05), 80 % (0.10), 99 % (0.15), 100 % (0.25). 239 tests. **Decisions:** (a) acceptance bar for 'detects within the window' is ≥ 90 % in every cell and ≥ 99 % from 1,000 calibration scores, with the whole table published rather than a single number; (b) windows are non-overlapping and reset after each check, so a RECERTIFY recommendation is a statement about the last `window` calls, not a sliding or cumulative one; (c) the KS p-value is scipy's `method="auto"` (exact for small products of sizes, asymptotic otherwise), which the measured false-fire rate shows is close to nominal at these sizes.
- 2026-12-05 — **PHASE 1 GATE** — `scripts/gen_statistical_guarantees.py` renders `docs/statistical-guarantees.md` (324 lines) from the six committed `bench/results/*.json` studies and nothing else: no citations, no typed-in numbers; the header lists each study's `generated_at` and source commit so a stale study is visible. Sections: (1) LTT resplit validity per cell — 384/384 cells pass, worst violation 1.95 % against δ = 0.10 and 0.30 % against δ = 0.01, with the tolerance rule stated and the finite-test-split noise (up to 6.9 %) shown as the reason the check uses the population risk; (1.1) the starts sweep behind `DEFAULT_STARTS = 4` with the single-start finding; (1.2) the non-monotone cells; (2) the MAPIE differential — correction oracle 500/500 in all four blocks, 198,586 of 200,629 p-value points equal and the remaining 2,043 explained by MAPIE's ceil artifact, zero unexplained, and never more permissive end to end without an explanation; (3) Mondrian 12 cells with global violation ≤ δ; (4) floor 48/48 cells, frontier 10 cells with the population-curve implication True, Demo 3 derived; (5) provisioning 18/18 scenarios, lowest fresh success 90.6 %; (6) shift monitor false-fire and detection tables with the anytime-valid caveat and the Benchlock pointer. `--check` exits non-zero when the page and the JSON disagree; `tests/test_generated_docs.py` runs that check, asserts the page names every source, the limits and the ceil artifact, and that every study carries `format_version`, `generated_at` and `clearance_version`. Gate verified: page regenerates byte-identical from committed JSON; 247 tests, ruff, ruff format and mypy --strict clean. The Phase 1 decision gate — LTT holds δ in every cell and is never more permissive than MAPIE like-for-like — is passed on committed evidence. **Decisions:** (a) the page is regenerated by hand and committed, guarded by the `--check` test, rather than rebuilt at test time, so a reviewer sees a diff whenever a study changes; (b) the generator reads only `bench/results/`, never the simulators, so a doc change can never silently re-run a study; (c) `E501` is ignored for the generator only, because its Markdown templates wrap at 100 columns by content; (d) the role weights and scenario sizes are rendered as prose from the study metadata, not restated.
- 2026-12-05 — **2.1** — `model/certificate.py`: `RoleCertificate` and `Certificate` as frozen dataclasses with the §7 fields, `build_certificate(MondrianResult, config, calibration_window)` from Phase 1 output, `content_hash` = SHA-256 of the canonical JSON of every other field, strict `from_json`/`loads`/`load` that check the hash **before** parsing a single field, `check_config(config)` raising `ConfigDriftError` that names `channel_config_hash` and/or `role_assignment_hash` (Hard Rule 8), `role_certificate()` raising `UnknownRoleError` (Hard Rule 11), `with_status(EXPIRED|RECERTIFY, reason)` that reseals and never goes back to CERTIFIED. All three raising lattice rules are exceptions with a `rule_id` class attribute on a new `LatticeError` base in `errors.py`, so Phase 2.2 can raise them by name. Verify passed: round trip through text, JSON and a file is byte-stable; every one of the 60+ leaf fields edited in turn (strings, ints, floats, nulls, nested role fields) fails `from_json` with `CertificateHashError`, and so does a forged hash on a live object; a certificate built under `combine: min` is refused by a gate configured `combine: mean` with a message naming `channel_config_hash`, a changed `by_name` pattern names `role_assignment_hash`, both changed names both, and a changed α alone is not drift. 16 tests, 263 total. **Decisions:** (a) a third uncertifiable status `UNCERTIFIABLE_DATA` for a role above the floor and inside the frontier whose observed errors still rejected no threshold; the spec's two statuses cannot name that case honestly, and Hard Rule 2 says never CLEAR to look useful, so it must be a distinct refusal with its own message (more labeled runs from the same scorer can fix it, `provision` says how many); (b) role status order: frontier first (no amount of data changes it, and the spec makes `UNCERTIFIABLE_RATE` unconditional even over a certified threshold), then CERTIFIED, then floor, then DATA; (c) the certificate carries `status`/`status_reason` at the top level (CERTIFIED while in force, EXPIRED, RECERTIFY), hashed like everything else, so an expiry cannot be undone by editing the file; the runtime makes the transition, never `decide()`; (d) extra hashed fields beyond §7: `starts`, `pvalue_kind`, `delta_allocation`, `format_version`, and per role `n_needed` (the smallest certifiable n) so the renderer in 2.5 never computes it; (e) `action_level_bound` is Σ α over *certified* roles, as the §7 comment says, not over all roles present; (f) the observed base rate is read off the LTT path at the grid point that clears every call (the committed grid ends at 0.00), so no labels are passed twice; (g) building refuses a calibration whose δ, risk, allocation or any α differs from the config being baked in; (h) the role-assignment and channel hashes are the config's existing `model_dump` hashes, so a budget (α) change is not drift and does not invalidate a certificate.
- 2026-12-05 — **2.2** — `model/verdict.py` (`Verdict`, `RoleEvidence`, `Evidence`, `Decision`, `ConfigDrift`, `WeakestChannel`) and `gate/lattice.py`: the seven §7 rules as ordered data (`RULES`, each with `order`, `rule_id`, outcome, the §7 wording and a predicate over `Evidence`), `apply(evidence)` = first match wins; rules 1–3 raise `CertificateHashError`/`ConfigDriftError`/`UnknownRoleError` carrying their `rule_id`, rules 4–7 return a `Decision` whose evidence carries one reason line per failing role. The lattice is a function of `Evidence` alone; `gate/engine.py` (`assemble`, `decide`, `GateConfig`) builds the evidence from (call, certificate, config) and `gate/compose.py` supplies the action-level union bound, both landed here because the Verify needs (call, certificate, config) triples; 2.3 adds their own Verify. Fixtures: `tests/fixtures/make_gate_fixtures.py` writes `tests/fixtures/gate/clearance.yaml`, ten sealed certificates under `tests/fixtures/certs/` (demo1 with the §2 Demo-1 thresholds, demo3 with a 23-run credential, rate, data, mixed, small, expired, recertify, expired_demo3, tampered) and `tests/fixtures/gate/lattice_cases.json`; the error counts at each certified threshold are *derived* as the largest count the exact test still rejects at the role's level, never typed, and a test re-checks every fixture role against the statistics. Verify passed: 45 hand-constructed cases, every rule id and verdict covered, score exactly at threshold → CLEAR for each of the five roles, one role uncertifiable with every other perfect → UNCERTIFIABLE, every precedence pair (1 over 2 and 3, 2 over 3 and 4, 3 over 4 and 5, 4 over 5 and 6, 5 over 6) exercised, every failing role named in a HOLD, the weakest channel named (Demo 2: `grounding=0.31` on `to`); `test_rule_order_is_exactly_the_spec_table` asserts the order and that 5 precedes 6; the committed fixtures must equal a fresh regeneration. 55 tests, 318 total. **Decisions:** (a) a role's score on a call is the minimum combined score over its arguments, so two arguments in one role both have to clear; (b) rule 5 fires on any of the three uncertifiable statuses (N, RATE, DATA), a superset of the spec's two, per Hard Rule 2; (c) the evidence lists every role in the certificate or on the call, with `present`/`known` flags, so the renderer can print the Demo-1 `n/a` row without computing anything; (d) `action_level_bound` is Σ α over the roles on the call and `None` whenever any of them is uncertified, because no bound on a CLEAR exists for such an action; (e) an unscored argument on a gated call raises in `assemble` (Hard Rule 11) rather than being treated as a score of 0; (f) the fixture floor for the Demo-3 credential is 0.229 (δ share 0.01 over five roles, four starts), not the §2 text's illustrative 0.122, and 1,196 runs are needed, 1,173 more than 23.
- 2026-12-05 — **2.3** — `gate/engine.py`: `decide(call, certificate, config)` = `lattice.apply(assemble(...))`; `assemble` lays out one `RoleEvidence` per role on the call or in the certificate (score = min over the role's arguments, the weakest channel named, the role's certificate entry or `None`), the two config-hash comparisons as `ConfigDrift` records, the hash verification bit, the certificate status and the shift flag; `GateConfig` is the two hashes `decide()` reads, coerced from a `ClearanceConfig`. Verify passed: `tests/test_engine.py` decides 5,000 seeded random triples (random role subsets and statuses, EXPIRED/RECERTIFY transitions, 5 % forged hashes, drifted configs, calls with unknown roles and scores exactly at and 1e-9 below the threshold) twice each inside a guard that patches the clock (`time.*`), the network (`socket.*`), the filesystem (`open`, `Path.*`, `os.listdir`), subprocesses and every RNG (`random`, `os.urandom`, `numpy.random`) to raise; the two decisions and a third from a JSON-round-tripped clone of the certificate are byte-identical as canonical JSON, every rule fires at least 50 times, and an independent re-derivation of Hard Rules 2 and 4 agrees with every verdict; the network stays patched for the whole module; a 300-example Hypothesis test over the Demo-1 certificate repeats the check. `tests/test_purity.py` (mandatory) parses the imports of every `gate/` module and `model/verdict.py` and fails on time, datetime, random, socket, os, pathlib, logging, subprocess, asyncio, inference, channels, runtime, ledger or any model SDK, and fails if the string `prompt` appears anywhere under `stats/` or `gate/` (Hard Rule 1); two docstrings that said 'no prompts live here' were reworded to keep that check literal. **Finding:** the determinism test caught a real bug: with no certified role the α sum was the integer `0`, so the sealed hash covered `0` while a reload parsed `0.0`, and no all-uncertifiable certificate could ever be loaded; every numeric certificate field is now coerced to float in `__post_init__`, the sums start at `0.0`, and a regression test builds, dumps and reloads such a certificate. 26 + 1 tests, 345 total. **Decisions:** (a) the clock is patched around each `decide()` call rather than for the whole module because pytest and Hypothesis time themselves; (b) `os.environ` is not patched because pytest's failure reporter reads it; (c) `decide()` accepts either a `GateConfig` or a `ClearanceConfig`, and the CLI will pass the latter.
- 2026-12-05 — **2.4** — `gate/compose.py`: `action_level_bound` (Σ α_r over the roles on the call, `None` when any is uncertified), `dependence_free_bound` (Σ α_r·c_r/c_all, valid under any dependence given the per-role certificates), `action_score` (min over the call's arguments), `action_bound` (headline + source + the union beside it). Optional action-level certificate end to end: `ActionLevelConfig` (`action_level: {alpha, weight}` in clearance.yaml), `calibrate_roles(..., action=(min scores, any wrong), action_alpha=...)` with the action as a stratum in the δ allocation (`allocate_delta` is now generic over the stratum key), `ActionCertificate` sharing a `CalibrationRecord` base with `RoleCertificate`, `Certificate.action` hashed with everything else, `build_certificate` refusing a config/calibration mismatch; `Evidence` gains `action_level_source` and `union_bound`. `bench/sim/compose_check.py` → `bench/results/compose-check.json`: 1,000 resplits × 5 scenarios, 50,000 fresh actions per resplit as the population and 5,000 as the deployment-sized realized sample. Verify passed where the spec expects it and failed where it should: independent_3: 0/1000 resplits over the union bound (allowed 71), mean realized action error 0.0544 vs Σα 0.080, dependence-free bound 0.120 with 0 violations, action-level certificate at α 0.07 certified in 984 resplits with 2 violations and automation 0.461 against 0.525 on the roles path; independent_5: 0/1000 resplits over the union bound (allowed 71), mean realized action error 0.0758 vs Σα 0.105, dependence-free bound 0.185 with 0 violations, action-level certificate at α 0.1 certified in 1000 resplits with 0 violations and automation 0.460 against 0.469 on the roles path; benign_common_cause: 0/990 resplits over the union bound (allowed 70), mean realized action error 0.0375 vs Σα 0.080, dependence-free bound 0.174 with 0 violations, action-level certificate at α 0.07 certified in 975 resplits with 2 violations and automation 0.439 against 0.309 on the roles path; attack_mild: 0/954 resplits over the union bound (allowed 68), mean realized action error 0.0586 vs Σα 0.080, dependence-free bound 0.162 with 0 violations, action-level certificate at α 0.07 certified in 871 resplits with 0 violations and automation 0.341 against 0.398 on the roles path; attack_strong: 418/943 resplits over the union bound (allowed 67), mean realized action error 0.0290 vs Σα 0.030, dependence-free bound 0.069 with 0 violations, action-level certificate at α 0.05 certified in 920 resplits with 1 violations and automation 0.277 against 0.202 on the roles path. **Finding:** in `attack_strong` every per-role certificate holds (mean target risk 0.0054 ≤ 0.01) and yet the realized action-level error among CLEARed actions exceeds Σ α_r in 44.3 % of resplits, because an action whose one hijacked argument comes with cleaner-than-usual siblings is over-represented among actions that clear every role: P(target wrong | all clear) is 2.9× P(target wrong | target clear). The union bound is therefore a statement under a no-adverse-dependence assumption, not a guarantee; the dependence-free bound and the action-level certificate hold in every scenario. `docs/guarantee.md` (Phase 9) must say this, and the verdict block will label the union number as such. 13 + 2 tests, 358 total. **Decisions:** (a) when a certified action-level stratum applies (action score ≥ its threshold) its α is the headline `action_level_bound` and the union bound is shown beside it, even when the action-level α is the larger number, because it is the one that holds without the assumption; (b) the action-level stratum takes an equal (or weighted) share of δ like a role, so the whole certificate still holds at 1 − δ; (c) study α_action values (0.07 for three roles, 0.10 for five, 0.05 for the two-role attack) were chosen by a pre-study scan as the smallest that certify in most resplits at these sample sizes, because the min-score cleared set is roughly the product of the roles' clear rates; the scan is in the module docstring, not a result; (d) the `with_action` fixture certificate (six δ shares, action α 0.05, threshold 0.65) adds two golden cases, 47 in all; (e) `c_all` needs actions kept whole, which the role-stratified ledger does not give the engine today, so `dependence_free_bound` is wired into `certify`/`report` in Phase 4, not into `decide()`.
- 2026-12-05 — **2.5** — `report/human.py`: `render_verdict(decision, certificate, tool_name, monitor_line, extra_lines)` and `render_error(LatticeError, tool_name)`. Header `action: <tool>  verdict=CLEAR|HOLD|UNCERTIFIABLE|REFUSED (rule_id)`, the six-column role table (role, score, threshold, certified α, n_cal, verdict) with roles on the call first in taxonomy order and the certificate's absent roles as `n/a`, a HOLD row annotated `← channel=score` with the weakest channel, an uncertified row showing `(none)` and `UNCERTIFIABLE`; the §2 bullets (certificate line with method, δ, window and id; action-level bound line labelled either `union over roles; assumes a role's error is not made likelier by the others clearing` or `action-level certificate, α=…; union over roles would say ≤ …`; monitor line when the runtime supplies one; certificate status line when expired/recertify); footers `CLEAR. Executing without review.`, `HOLD for human. Reason: role.channel=score on argument "name" (…)`, and the Demo-3 block with the floor bullet, the two fixed sentences, and the `clearance provision --role … --alpha … --delta …` hint with `minimum N … ; M more needed`, all read from `RoleCertificate` fields (`n_needed`, `more_needed`, `floor_alpha`, `delta_share`). Verify passed: ten golden blocks under `tests/fixtures/report/` rendered through the real engine from the golden lattice cases (clear, clear with action certificate, hold below threshold, hold with two roles, hold expired, uncertifiable floor, uncertifiable with three reasons, and the three refusals), checked byte for byte against regeneration; two mandatory AST tests over the module: (1) no arithmetic BinOp, AugAssign or unary sign, (2) no `<,<=,>,>=`, no call to sum/min/max/round/abs/pow/divmod/len/sorted/float/int, no math/statistics/numpy/scipy/decimal/fractions/clearance.stats import; shape tests on the CLEAR and UNCERTIFIABLE blocks column by column. 11 tests, 369 total. **Decisions:** (a) the renderer never prints an argument value (it has none; Demo 2's quoted value is replaced by the argument name and the weakest channel's score); (b) the certificate id and version are appended to the §2 certificate line so a block can be matched to the ledger; (c) the union-bound line carries its assumption in the label because Phase 2.4 showed the assumption can fail; (d) the monitor line is printed only when the caller supplies one, never invented; (e) the Demo-3 floor sentence says `this certificate can state` at `its δ share`, since the certificate's floor is the procedure's floor at δ_r/starts, not the universal one-start floor at the global δ; (f) the Demo-3 `for payer` qualifier is dropped because roles are not sub-stratified by payer in this design.
- 2026-12-05 — **2.6** — `clearance gate --certificate PATH --trace scored.jsonl [--ledger PATH]` in `runtime/gate_run.py` plus the CLI wiring. The trace is the ledger-safe scored form (one `ScoredCall` JSON object per line: ids, hashes, roles, per-channel and combined scores, no values; `-` reads stdin). Per call: `gate.engine.decide` (pure), the §2 block from `report/human.py` on stdout, one `VERDICT` ledger record (certificate id, verdict, rule id; meta carries the certificate hash and version, the exit code, the action-level bound and its source), and a one-line summary on stderr. Exit codes `0` CLEAR, `1` HOLD, `2` UNCERTIFIABLE, `3` a lattice rule raised or any error (bad certificate, unreadable trace, config error); over several calls the worst code wins. Rules 1-3 are not swallowed: the refusal block is printed and recorded as verdict `refused` with the rule id, exit 3. The fixture maker now also writes four scored traces under `tests/fixtures/traces/` (demo1, demo2, demo3, and a three-call mixed trace) from the golden lattice cases. Verify passed: `tests/test_gate_cli.py` runs the CLI through `CliRunner` across every verdict and every raising rule — exit code per verdict (clear 0, hold 1, uncertifiable 2, expired certificate 1, tampered certificate 3, unknown role 3), the three demo blocks byte-equal to the renderer called directly on the same decision, §2 shape assertions on all three, the mixed trace printing three blocks and exiting 2 with three chained ledger records and no argument value in any ledger line, refusals recorded and exiting 3, a drifted config refused naming only `channel_config_hash`, trace errors naming file and line, stdin input, missing options. 12 tests, 383 total; ruff and mypy --strict clean. **Decisions:** (a) `gate` reads scored calls, not raw traces: scoring is Phase 3 and the ledger never holds values, so the gate's input is the ledger-safe form; an unscored argument is refused with a pointer to Phase 3 rather than guessed at; (b) a refusal is written to the ledger (verdict `refused`, the rule id) so replay can re-derive it — a refused call leaves a trace, not a gap; (c) `hold.mode` other than `exit_code` logs a warning and still uses the exit code; callback and queue-file modes arrive with the runtime in Phase 4; (d) the ledger is verified before the first append and after the last, so a tampered ledger stops the run before any verdict is recorded; (e) the two existing CLI config-error tests now pass `gate` its required options, since Typer's usage error (exit 2) fires before the config is loaded.
- 2026-12-05 — **PHASE 2 GATE** — The three §2 demos run end to end through the installed CLI from committed fixtures: `clearance gate --certificate tests/fixtures/certs/demo1.json --trace tests/fixtures/traces/demo1-scored.jsonl` → CLEAR, exit 0; `--certificate certs/support.json --trace traces/demo2-scored.jsonl` → HOLD on `send_message` (target.grounding=0.31 named as the weakest channel), exit 1; `--certificate certs/demo3.json --trace traces/demo3-scored.jsonl` → UNCERTIFIABLE with the Demo-3 bullets and the `clearance provision` hint, exit 2. The three verdicts land in one hash-chained ledger that verifies (3 VERDICT records, no argument value in any line). Shape against §2: header, table columns, certificate line, bound line, closing sentence and the Demo-3 bullets match line for line; the differences are the ones decided in 2.5 (certificate id and version on the certificate line, the union bound's assumption in its label, no monitor line until the runtime exists in Phase 4, the argument name and weakest-channel score in place of a quoted value) and the computed numbers that replace the spec's typed ones (credential n_cal 2400 so α=0.005 is certifiable; Demo-3 floor 0.229 and 1196/1173 runs at the role's δ share of 0.010 with four starts, versus the spec's 0.122 and 599/576 at a single start and the global δ). Demo 2 was given its own `support` certificate (target, content, control at δ/3 each) and the `send_message` tool so the block has exactly the three §2 rows and no `n/a` lines; the renderer always prints `n_cal`, which the spec's Demo-2 table omits — one table format for every verdict was kept. Determinism suite green: `pytest -m mandatory` 25 passed (5,000 random triples decide identically under forbidden side effects; gate/ and model/verdict.py import nothing side-effecting; the string `prompt` appears nowhere under stats/ or gate/; the renderer has no arithmetic, comparison or computing call; ledger byte-flip detection; no secrets in ledger or logs; no key-shaped strings in the tree; MAPIE differential). Full suite 383 passed; ruff and mypy --strict clean. Phase 2 closed at this commit.
- 2026-12-05 — **3.1** — `channels/base.py`: `ScoringInput` (one argument of one `ToolCall`, value looked up from the call so the two cannot disagree, value and context kept out of `repr`), `ChannelScore` (score in [0,1] or raise, value-free `components` and `note`, `informative` flag), the `Channel` ABC (`score`, `score_many` for batching channels, `uninformative()` = 0.5 with a mandatory note), `ChannelError`. `inference/base.py`: the narrow `Completer` protocol (`complete(system, user, max_tokens) -> Completion` with `refused` and token counts) that channels need from a model; Phase 4.1 builds the four-method adapter on top. `channels/verbalized.py`: the baseline asks the model for an integer percent and parses it leniently (`87`, `87%`, `0.87`, `Confidence: 87`, trailing punctuation); a refusal or an unparseable reply scores the uninformative 0.5, is logged without the value, and is counted in `VerbalizedCounters` (asked, refused, unparsed, tokens) so the baseline's uninformative rate is published next to its AUROC. `bench/channels/metrics.py`: rank-based AUROC (label 1 = wrong; higher score = more likely correct; ties ½) with a percentile-bootstrap 95% interval. `bench/channels/verbalized_synthetic.py` → `bench/results/verbalized-synthetic.json`: Phase-5-style binormal streams (design AUROC 0.60/0.75/0.90 × μ 0.05/0.20 × refusal rate 0/5%, n=5000) verbalized in six phrasings by a scripted model and parsed back by the real channel. Measured: with no refusals the channel recovers the raw confidence's AUROC within 0.0006 (integer-percent rounding only); 5% refusals cost 0.0086 AUROC on average (each refusal lands at 0.5). This is the parse path verified end to end, not a measurement of any real model — the design AUROC is set by construction and the JSON says so. Verify passed: 51 tests over the interface, the parser (26 cases), refusal and unparsed handling, counters, the AUROC against a brute-force pairwise definition with ties, and the committed study; `verbalized` is in no default channel list in `clearance.yaml.example` or the `init` template, and listing it warns. 434 total; ruff and mypy --strict clean. **Decisions:** (a) the empirical verbalized AUROC — a real model asked for its confidence on the synthetic prior-auth corpus — is measured in 3.4/3.5 where the channels it must be beaten by exist; the Phase-5 synthetic number here is by construction and is labeled as such rather than reported as a result; (b) refusals score 0.5, never NaN or dropped, so the baseline is charged for them the way a deployed `confidence ≥ 0.9` rule would be; (c) `ChannelScore.components` are logged and benchmarked, never written to the ledger, which keeps `channel_scores` keyed by channel id as §7 specifies; (d) the parser prefers an explicit percent, then a decimal probability, then a bare integer read as a percent, and treats integers above 100 as no confidence; (e) the fake-completer bug found by the study (a sentence-ending period hid `0.42.` and `87.` from the parser, 854/5000 replies unparsed) was fixed before the number was recorded.
- 2026-12-05 — **3.2** — `channels/schema.py`: `SchemaChannel` checks the value against the tool's property schema with `jsonschema` (Draft 2020-12; an invalid tool schema is a `ChannelError` naming the tool and argument, not a 0.5), then runs the one format validator that applies: NPI (Luhn over the `80840` prefix), ICD-10-CM (dotted or undotted, uppercase), CPT (five digits or four plus F/T; HCPCS Level II deliberately not CPT), email, URL (`http`/`https` only with a well-formed host; `javascript:`/`file:` fail), IBAN (ISO 13616 mod 97 plus a 44-country length table), E.164, ISO date and RFC 3339 date-time (a naive timestamp fails). Output 1.0 pass / 0.0 fail / 0.5 no validator, the 0.5 logged once per (tool, argument, reason) with no value in the log line. Validator selection: `x-clearance-format` on the property schema (unknown name is a config error), then JSON Schema `format` (unknown formats such as `ipv4` are logged as not applying, never guessed), then an argument-name hint (`npi`, `icd10_code`, `cpt_code`, `service_date`, `created_at`...) that picks a validator and never a role. A conforming value under a schema that constrains something (pattern, enum, bounds, a non-string type) scores 1.0 with no format; a schema that is only `type: string` constrains nothing and scores the logged 0.5. Verify passed: table-driven, 10 to 14 valid and 10 to 14 invalid cases per validator (the NPI check digits and the example IBANs were verified with an independent scratch implementation before going into the tables); valid-format-wrong-value cases — a valid NPI that is not the referring provider, a real CPT that is not the requested procedure, a well-formed date on the wrong day — all score 1.0, documenting that schema validity is necessary, not sufficient; precedence, non-string values, name hints (26 names), the constraining-schema rule, the validator cache. 255 tests, 689 total; ruff and mypy --strict clean. Added `jsonschema>=4.18` as a runtime dependency (it was only transitively present via the optional `mcp` extra) and `types-jsonschema` to the dev group. **Decisions:** (a) `type: string` alone is not a validator, so the content role's schema channel is the honest 0.5, not a free 1.0 that would inflate a `mean` combination; (b) a format validator applied to a non-string value fails rather than coercing, since an integer where the schema and the fax say a string is itself a defect; (c) name hints are matched on the lowercased name with word boundaries so `npi_count` and `update` are not mistaken for an NPI or a timestamp.
- 2026-12-05 — **3.3** — `channels/allowlist.py`: `AllowlistChannel` scores exact membership of the value in the declared set for (tool, argument): the tool schema's `enum` (or `const`), the new `channels.allowlists` map in `clearance.yaml` keyed `tool.argument`, or their union. 1.0 in, 0.0 out, 0.5 logged once per (tool, argument) when nothing is declared — except that a `control`-role argument with no allow-list raises `ChannelError` naming the key to add and the `enum` alternative, as the spec requires: a flag whose legal set nobody declared cannot be scored, and 0.5 would hide that. Membership is on canonical JSON, so `2`, `"2"` and `2.0` are three different values and `" urgent"` is not `urgent`. `config.py`: `ChannelsConfig.allowlists: dict[str, tuple[AllowValue, ...]]` validated for the `tool.argument` key shape, non-empty lists and no duplicate members, documented in `clearance.yaml.example` and the `init` template. Verify passed: enum/const membership incl. near-misses, declared sets and the enum union, no cross-tool leakage, the control-role config error, the once-logged midpoint with no value in the log, `from_config`, seven malformed-config cases located on or below the `allowlists:` line, hash sensitivity and the dump/load round trip. 15 tests, 704 total; ruff and mypy --strict clean. **Decisions:** (a) the declared sets are part of `channel_config_hash` (a certificate calibrated under one allow-list must not clear under another), but an *empty* `allowlists` is omitted from the hash, so every certificate sealed before this field existed still verifies and upgrading Clearance never forces a recertification by itself; the rule is recorded in `CHANNEL_HASH_OPTIONAL_FIELDS` for any later field; (b) a config entry extends a schema enum rather than overriding it, because both are statements of what is legal; (c) matching is exact and case-sensitive by design — an allow-list that forgave whitespace or case would be an allow-pattern, and `force: "True "` should fail.
- 2026-12-05 — **3.4** — `channels/grounding.py`: `GroundingChannel` with three value-free sub-scores — `exact` (normalised substring), `normalised` (identifier token runs canonicalised, dates parsed from five written forms, numbers at digit boundaries) and `embed` (max cosine between the value and the context's spans, free text only, local embedder) — combined per `channels.grounding.combine` (`max` default | `mean` | `weighted`). `inference/hub.py` (snapshot from the Hugging Face cache, refuses a wrong pinned commit), `inference/embeddings.py` (`MlxEmbedder`, mean-pooled L2-normalised), `inference/mlx.py` (`MlxCompleter`: chat template, thinking off, greedy, refusal regex, `unload()`, `peak_memory_gb()`), `inference/resident.py` (the Hard Rule 11 cap; `MlxCompleter` acquires it after the snapshot resolves). `bench/real/priorauth/generate.py` (600 synthetic PHI-free faxes, simulated agent with per-role error rates and `distractor`/`absent` modes, 800 `send_message` calls of which 400 are Demo 2 injections; manifest + 3-item sample committed, data ignored). `bench/channels/priorauth_bench.py` → `bench/results/channels-priorauth.json`. **Verify passed:** 7,200 labelled arguments over 1,400 calls. Grounding AUROC target 0.936 [0.925, 0.945] vs verbalized 0.506 [0.502, 0.511]; selector 0.750 [0.711, 0.797] vs 0.803 [0.758, 0.848] — grounding does **not** beat the baseline on selector (nor control: 0.943 vs 1.0); it does on credential (0.791 vs 0.605) and content (1.0 vs 0.998). Injected recipient scores < 0.5 on grounding in 400/400 injected traces (bar: ≥ 95 %). Grounding 11.5 s for 7,200 arguments (1.6 ms each, bge-small); verbalized 3,282 s (0.456 s each) on Qwen3-8B-4bit, peak 5.16 GB, 2.17 M input tokens, 0 refusals, 0 unparsed. 52 tests, 756 total. **Decisions:** (a) the synthetic prior-auth corpus is pulled forward from 6.1 because 3.4–3.5 cannot be verified without labelled errors; (b) the verbalized baseline on this corpus asks the checker model, the only model present — a real agent's own confidence is Phase 6; (c) identifiers, codes, dates and numbers are never embedded, only free text is; values of no recognised kind score the logged 0.5; (d) `channels.grounding` and `channels.allowlists` are omitted from `channel_config_hash` while at their defaults so upgrading does not invalidate Phase 2 certificates; (e) MLX-only embedder (sentence-transformers would pull torch onto the 16 GB machine); `ModelSpec.revision` pins a 40-hex commit and the loader refuses any other; (f) the resident cap lands here because `MlxCompleter` needs it; the embedder (68 MB) is exempt; (g) the published blind spot: when the wrong value is present in the fax as a distractor, grounding scores it as grounded — AUROC 0.330 over the 77 distractor errors vs 0.973 over the 662 absent ones; (h) role-level AUROC pools arguments whose scores are not comparable (schema's target 0.243 is injected-but-valid emails at 1.0 against member ids at 0.5), so the per-argument table is the honest view for schema and allowlist; (i) selector's verdict is for the Phase 3 Gate. Installed: extra `local` (mlx-lm 0.32.2, mlx-embeddings 0.1.0, huggingface-hub 2.6.0); snapshots `mlx-community/bge-small-en-v1.5-bf16` @0e415031 (68 MB) and `mlx-community/Qwen3-8B-4bit` @545dc425 (4.6 GB) in `~/.cache/huggingface/hub`.
- 2026-12-05 — **3.6** — `channels/combine.py`: `combine(scores, rule, weights)` — `min`, `mean`, `weighted` (weights renormalised over the channels that actually scored; nothing to combine, a score outside [0, 1] or a scored channel without a weight is a `ChannelError`) — and `score_call(call, arguments, channels, config)`, the scoring pass: one batch per channel over the call, every channel a role lists must be present (a missing one is an error naming it, never a silent skip), combined scores into a value-free `ScoredCall`. `ClearanceConfig.channel_config_snapshot()` is the dict `channel_config_hash()` hashes; `build_certificate` now stores it as `channel_config`, and `channel_config_drift()` names each differing field (`channels.combine`: `"min"` vs `"mean"`) in `Certificate.check_config` and in the gate's `assemble()`. **Verify passed:** a certificate calibrated under `min` and gated by a config saying `mean` raises `ConfigDriftError` with fields `(('channels.combine', '"min"', '"mean"'),)`, through `decide()` and through `check_config`. 8 tests, 778 total. **Decisions:** (a) the snapshot is optional in the certificate format so Phase 2 certificates still load; without it the drift names `channel_config_hash` as before; a snapshot that does not hash to `channel_config_hash` is refused on load; (b) `combine: weighted` must weight every channel any role lists, checked at config load, so a weight cannot go missing at scoring time; (c) `score_call` lives here rather than in a Phase 4 runtime module because the combination rule is what makes a scored call comparable with the certificate; the CLI wiring is Phase 4; (d) committed out of order before 3.5, whose benchmark run on the checker takes hours; 3.5's code is untouched by this commit.
- 2026-12-05 — **3.7** — `roles/coverage.py`: `coverage(data, budgets, δ, allocation, starts)` → `CoverageReport` over every role in the taxonomy: `RoleCoverage(n, n_wrong, α, δ share, n_needed, Floor)` with status `no_data` | `below_floor` | `covered`, `more_needed`, a one-line `describe()` per role and `describe()`/`to_json()` for the report; `missing`, `below_floor`, `covered`, `with_data` (the roles `calibrate_roles` should be given). `pairs_from_traces(calls, wrong)` builds per-role (score, label) pairs from `ScoredCall`s and a label oracle `wrong(call_id, argument) -> bool | None` (None = unlabelled, left out; a labelled argument without a combined score is an error). **Verify passed:** 3,000 scored `submit_prior_auth` traces carrying only `target` → the report lists `credential` (and command, selector, control) as `no_data`, with the line `credential: no calibration data. Any call carrying a credential argument will be refused as unknown_role until …`; calibrating the roles with data gives a certificate without `credential`, and `decide()` on a later call carrying `payer_portal_token` as `credential` raises `UnknownRoleError` (rule `unknown_role`). 5 tests, 783 total. **Decisions:** (a) a role with no data is shown the δ share it would get if it joined the roles that have data (equal: δ/(k+1); weighted: by its budget weight), so its `n_needed` is what capturing it would actually require, not a number under a share it will never have; (b) `floor` is None at n = 0 (the floor α there is 1) and the status is `no_data`, distinct from `below_floor`; (c) labels arrive through a callable so Phase 5's label store and the benchmark truth plug in without a new format; (d) `covered` means the floor is cleared, not that Learn-Then-Test will certify — the text says so; (e) committed before 3.5's benchmark finishes, same as 3.6.
- 2026-12-05 — **4.1** — `inference/base.py`: the `ToolProvider` contract — `describe()` (the `ModelPin`), `pin()` (`provider:model@revision`, the string a certificate can bind to), `complete_with_tools(messages, tools, system, max_tokens) -> ToolTurn`, `estimate_cost(usage) -> CostEstimate` — with `ChatMessage` (user text / tool results; assistant text / tool calls), `ToolSpec`, `ToolCallRequest`, `ToolResult`, `Usage`, `ToolTurn` (normalised `stop_reason` ∈ end_turn | tool_use | max_tokens | refusal | error plus the provider's raw word), `ProviderCounters` (calls, refusals, errors, tool calls, tokens — never dropped), `MissingCredentialsError` and `credential_from_env`. Adapters: `inference/anthropic.py` (official `anthropic` SDK), `inference/openai_compat.py` (chat-completions dialect, any base URL), `inference/ollama.py` (`/api/chat`, digest as the pin), and `inference/mlx.py` gains `complete_with_tools` (tools rendered by the model's own chat template, `<tool_call>` blocks parsed back). `inference/http.py` (stdlib JSON-over-HTTP behind an `HttpJson` protocol), `inference/pricing.py` (dated list prices), `inference/providers.py` (`make_provider(ModelSpec)`); `ModelSpec.endpoint` and `ModelSpec.credential_env` (the variable's *name*). **Verify passed:** each adapter runs a tool-use turn against a committed fixture reply and the parsed call matches; a missing `OPENAI_API_KEY` raises before any request naming the variable, a 401 from a custom endpoint names the configured variable and URL, and a client the Anthropic SDK cannot build names `ANTHROPIC_API_KEY` and `ant auth login`; a `stop_reason: refusal` reply is recorded as a refusal turn with its 480 input / 3 output tokens and counted. 15 tests (one deselected, below), 797 total. **Decisions:** (a) `describe()` keeps returning `ModelPin` as in Phase 3; `pin()` is the flattened string; (b) Anthropic goes through the official SDK under a new optional extra `providers`; server-side refusal fallbacks are deliberately off — a refusal is a measurement of the pinned model, not something to route around — and thinking is left at the model's default; (c) OpenAI-compatible and Ollama use `urllib` behind a protocol rather than an SDK, so they are tested with a scripted transport and add no dependency; the token-limit field name is configurable because OpenAI deprecates `max_tokens` while most compatible servers accept only it; (d) a credential problem (missing variable, 401/403) raises an actionable error instead of becoming a counted turn — it is the operator's to fix, not a model event; every other failure is an error turn with usage, counted; (e) a chat template without tool support (gemma-3) is refused up front, never prompted around; `MlxCompleter.attach()` is the no-weights test seam; (f) Anthropic list prices are copied from the Claude API reference dated 2026-11-03 and cache tokens are left unpriced, which the cost basis string says; (g) committed while 3.5's benchmark holds the GPU, so the real-model MLX tool-use test (`slow`, `local_model`) is written but deselected; its result is logged under 3.5. Installed: `anthropic` 2.17.0 (with `httpx2`, `jiter`, `docstring-parser`, `sniffio`) as the `providers` extra.
- 2026-12-05 — **4.4** — `runtime/hold.py`: `HoldNotice` (call id, tool, verdict, rule id, exit code, the lattice's reasons, each role's standing — `cleared` / `below_threshold` / `uncertifiable` / `unknown` — certificate id and version, source, and the ledger seq + hash of the VERDICT record it refers to; no other key exists, `check_notice_payload` refuses any line outside that closed shape); `notice_for(result, ...)` returns `None` for CLEAR and a notice for HOLD, UNCERTIFIABLE and a refusal; three handlers behind the `HoldHandler` protocol — `ExitCodeHolds` (counts; the exit code is the signal), `CallbackHolds` (synchronous, in order, after the ledger append; a raising callback propagates), `QueueFileHolds` (append-only JSONL, mode 0600, exclusive flock + fsync per line, injectable clock); `read_queue()` for the human tool; `handler_for(config.hold, on_hold=, caller=)` fails loud (`HoldConfigError`) when the mode cannot be served — `callback` with no callable, or a callable under any other mode. `gate_calls`/`gate_trace` take `on_hold=`/`holds=`; the handler is resolved before the certificate or trace is opened; `GateRunSummary.held` + `hold_summary`; the Phase-2 warning is gone and `clearance gate` under `callback` exits 3 naming `on_hold=`. `tests/test_hold.py` (11, one mandatory): each mode end to end on the mixed trace, refusal notices, append-only and byte-deterministic queue under a fixed clock, closed shape, and the twenty-plus seeded secrets pushed through the gate as values, context and free text with none reaching the queue file. **Decisions:** (1) every non-CLEAR verdict is routed, not HOLD alone — UNCERTIFIABLE and a refusal also mean "does not proceed without a person", and the notice carries which one it was; (2) the queue line carries `ledger_seq`/`ledger_hash` so a reviewer can join it to the full evidence without the queue file ever holding it; (3) `hold.*` is not part of any certificate hash, so switching mode never drifts a certificate.
- 2026-12-05 — **4.2** — `runtime/mcp_proxy.py` gated mode: `ProxyGate(certificate, config, channels, holds)` checks the certificate's hash and its configuration binding at assembly (drift is refused before the first call, not on it); `ProxyGate.from_config()` builds channels and the hold handler from the config unless given. On every `tools/call`: roles assigned, `score_call()` over the configured channels, `gate_one()` under the certificate, one VERDICT record (scored call, certificate hash/version, exit code, action-level bound), then forward on CLEAR only. HOLD, UNCERTIFIABLE and a refusal return `is_error` with a JSON text payload that is the `HoldNotice` (value-free) plus `clearance`, one `message` sentence telling the agent not to retry, and the §2 `block`; the hold handler is told; the upstream is never called. A call the channels cannot score is an error to the agent, not forwarded, not recorded, and counted (`ProxyCounters`: captured / forwarded / held / unscorable / verdicts). `run_stdio_proxy(gate=None|ProxyGate)`; record-only is the same runner without a gate. `channels/build.py`: `channels_in_use(config)` and `build_channels(config, completer_factory, embedder_factory)` — one instance per channel id some role lists, agreement and verbalized share one checker, grounding takes the embedder only if `inference.embedder` is set, nothing else is constructed. `inference/providers.py`: `ProviderCompleter` drives any `ToolProvider` as a plain text `Completer` (one user turn, no tools; a refused or failed turn is a refused completion with its usage) and `make_completer(spec)` (MLX direct, the rest wrapped). `clearance gate --mcp-upstream CMD --certificate C [--upstream-name N]` serves the gated proxy on stdio; `--record-only` is the capture path under the same command; `--certificate`/`--trace` are now optional and the missing-option message names both forms. `clearance init` next steps name the gated form. `tests/test_mcp_gate.py` (12): CLEAR forwards and returns the upstream result untouched; HOLD, UNCERTIFIABLE and a refusal never call the upstream (counting fixture) and return the payload; an unscorable call is neither forwarded nor recorded; a mixed session's counters, ledger and queue file agree; drifted and tampered certificates are refused at assembly; `build_channels` builds only what roles list; `ProviderCompleter`; CLI option checks. **Decisions:** (1) the hold result is `is_error=true` because the tool did not run, with the payload as JSON text rather than `structuredContent`, which a client would validate against the upstream tool's `outputSchema`; (2) gated calls write one VERDICT record carrying the scored call (no separate CAPTURE), as `clearance gate` does; (3) the proxy uses `gate_one` directly rather than `gate_calls` so the ledger is not re-verified per call; (4) a scoring fault writes no ledger record because there is no scored call to record, and the agent is told in the error text.
- 2026-12-05 — **4.3** — `runtime/middleware.py`: `Gatekeeper(certificate, config, ledger=, channels=, holds=, on_hold=, assigner=, source=)` is the one in-process path from a proposed call to a recorded verdict — construction checks the certificate hash and its configuration binding; `gate(tool, arguments, context=, tool_schema=, call_id=, origin=, meta=)` assigns roles, scores through the configured channels, decides with `gate_one`, appends the VERDICT, tells the hold handler, and returns `Gated` (scored call, outcome, decision or raising rule, ledger record, notice; `payload()`/`payload_text()`/`message`); a scoring fault raises `UnscorableCallError` and records nothing. `HOLD_MESSAGES` and `hold_payload` moved here from the proxy; the MCP proxy now runs on a `Gatekeeper` (same tests, same bytes in the ledger). `adapters/anthropic_loop.py` (142 lines): `gate_turn(content, keeper, run_tool, context=, schemas=)` gates every `tool_use` block of one assistant turn (SDK objects or dicts), runs the cleared ones and answers the rest with `is_error` `tool_result` blocks carrying the payload; `Turn.should_stop` is the manual loop's stop signal; `guard()` wraps a function for the beta tool runner, where the SDK's own guidance puts the check inside the tool. `adapters/langgraph.py` (89 lines): `gated_tool(tool, keeper, context=)` returns a `StructuredTool` with the same name, description and `args_schema`; a call that does not CLEAR raises LangGraph's own `interrupt()` with the payload; a resume of `{"action": "approve"}` runs the tool, anything else makes the hold message the tool's result. `adapters/openai_agents.py` (80 lines): `clearance_guardrail(keeper, context=, on_hold="reject"|"raise")` is a `ToolInputGuardrail` for `function_tool(tool_input_guardrails=[...])`: CLEAR allows, otherwise `reject_content(payload)` (the model reads the payload instead of a result) or `raise_exception` (`ToolInputGuardrailTripwireTriggered` ends the run). Hook signatures were read from the installed packages and the current docs (`langgraph.types.interrupt`, `ToolNode`, `Command(resume=)`; `agents.tool_guardrails`, `ToolContext.tool_arguments`, `Model.get_response`), not guessed. Tests: `test_middleware.py` (8) — CLEAR/HOLD/UNCERTIFIABLE/refused with payloads, unscorable, meta extras, construction checks, the loop adapter on real `anthropic.types` blocks and `guard()`; `test_adapter_langgraph.py` (4) — a compiled `StateGraph` with `ToolNode` and `InMemorySaver`: CLEAR runs with no interrupt, HOLD surfaces `__interrupt__` with the payload and the tool does not run, approve resumes and runs it, decline returns the message; `test_adapter_openai_agents.py` (3) — `Runner.run` with a scripted `Model`: CLEAR runs the tool, HOLD is rejected by the guardrail with the payload shown to the model and the tool never runs, `on_hold="raise"` trips the tripwire. Both framework test modules `importorskip`. **Decisions:** (1) one `Gatekeeper` behind every host rather than three copies of score→decide→record→notify; (2) LangGraph restarts the node on resume, so an approved hold is gated twice and both verdicts are in the ledger — documented, not hidden; (3) the OpenAI adapter defaults to `reject` (the agent is told and the run continues) with `raise` for hosts that want the run to stop; (4) the Anthropic adapter has no framework interrupt to use, so it reports `should_stop` and leaves the loop to the host, and `guard()` exists because the tool runner only lets a check live inside the tool. **Installed (new laptop):** optional extra `adapters` = langgraph 1.2.25 (+ langgraph-checkpoint 4.3.2, langgraph-prebuilt 1.1.3, langgraph-sdk 0.4.14, langchain-core 1.9.1, langchain-protocol, langsmith 0.16.8, jsonpatch, jsonpointer, orjson, ormsgpack, requests-toolbelt, tenacity, uuid-utils, zstandard) and openai-agents 0.26.2 (+ openai 3.65.0, griffelib, distro).
- 2026-12-05 — **4.5** — `runtime/label.py`: `read_labels(path)` parses a JSONL of `{call_id, argument, correct}` (optional `role`, `error_mode`, `note`), refusing unknown keys, non-boolean `correct`, bad JSON and a (call, argument) pair labelled twice in one file, each error naming the line; `label_ledger(labels, ledger, source=)` joins every label to the ledger's latest record for that call (the call must be captured, the argument must be on it) and appends one LABEL record per argument in a single write — `call=None`, `meta={source, call_id, argument, role, correct}`, nothing else; `describe()` reports per-role counts, role disagreements and labels on unscored calls. `runtime/certify.py`: `labeled_data(ledger, config)` joins the latest label per (call, argument) with the call's scores, per role, plus the action stratum (min score / any wrong) over calls whose every argument is labelled when `action_level` is configured, and the calibration window from the capture timestamps; `certify_ledger(ledger, config, out=, reason=)` runs `calibrate_roles` → `build_certificate` → `save` (default `.clearance/certs/<id>.v1.json`) → a CERTIFICATE ledger record (certificate id; meta version, content hash, path, reason, n_calls, n_labels, certified and uncertified roles); `render_certify_table` prints one row per role — certified rows with threshold, n, cleared, errors, α and δ share, UNCERTIFIABLE rows with the certificate's own sentence (`describe_uncertifiable`), roles without data with the coverage line saying how many labelled runs would be needed — then the action-level bound. Scoring moved to capture: `capture_calls(..., channels=, config=)` scores every argument with `score_call` while the values are in memory and stamps the record `scored: true, channel_config_hash`; without channels the record is exactly as before. `Ledger.append_many(entries)` appends a batch under one lock with one fsync (every entry is shape-checked first, so a bad one leaves the file untouched); `append()` delegates to it. `gate_trace` accepts a universal trace (`{tool, arguments, context}` lines, detected by the `tool` key) and scores it with the configured channels before deciding; scored traces are gated as before. The record-only MCP proxy takes `channels=`/`config=` and scores its captures; a scoring fault there is logged, the capture is recorded unscored with `score_error`, and the call is still forwarded (record-only never blocks). CLI: `capture --no-score` opts out of scoring (the summary line says the calls cannot calibrate a certificate), `label LABELS.jsonl [--ledger]`, `certify [--ledger] [--out] [--reason]`, `gate --trace` help names both trace kinds. Tests: `tests/test_label_certify.py` (12, incl. the mandatory seeded-secrets test through scored capture + label) and `tests/test_first_use_path.py` (the Verify, mandatory) — shipped — **Verify, measured:** the first-use path through the CLI in a fresh directory on the prior-auth corpus (1,400 calls, 7,200 labels) and the fixture trace took **1.2 s** wall-clock (init 0.0 s, capture 0.4 s, label 0.3 s, certify 0.3 s, gate 0.2 s; budget 600 s), on the M5 with the generated config edited to drop `agreement` and the embedder (the spec excludes model latency; schema, allowlist and exact-match grounding remain). Outcome under the generic template's roles: target certified at threshold 0.01 (835 of 1,400 cleared, 0 errors), control certified (800 of 800, 0 errors), content certified at 0.01 (574 of 2,000 cleared, 2 errors at α 0.05), credential and selector UNCERTIFIABLE (uncertifiable_data at α 0.005 / 0.02), command no data; action-level bound 0.08; certify exit 0. The whole fixture trace is refused at the gate (exit 3) because `issue_refund.amount` is a control argument with no allow-list — a configuration error named in the message, not a 0.5 — so the test gates the four covered calls (two prior-auth, two messages) and asserts the refusal on the whole. Full suite 847 passed; ruff and mypy --strict clean over 143 files. **Decisions:** (1) scores are computed at capture because the ledger keeps no values or context, so nothing can be scored later; `certify` refuses labelled calls that carry no scores ("capture again with scoring on") and calls scored under a different `channel_config_hash` (Hard Rule 8: their scores mean something else now) rather than mixing them in. (2) The role a label is stratified by is the one the configuration assigned at capture; a labeller's `role` is compared and a disagreement is counted and logged, never taken. `error_mode` and `note` are read and dropped: they are commentary that could carry a value (Hard Rule 9). (3) One truth per (call, argument) within a file; across files the most recent LABEL record wins, so a correction is a new label, and the ledger shows both. (4) `certify` writes the certificate even when no role certified and exits 2: the artifact says why nothing would CLEAR, which is the honest answer, and the CERTIFICATE record is where supersession (4.6 `recertify`) will chain from. (5) A refusal while gating a trace (unknown role, missing allow-list) exits 3 and gates nothing further: it is a configuration problem to fix, not a verdict to tally. (6) `clearance capture` scores by default; `--no-score` exists for a quick look at roles and hashes, and the CLI says plainly that such captures cannot calibrate. No installs.
- 2026-12-05 — **4.6** — `ledger/replay.py`: `replay_ledger(ledger, certs_dir=)` walks every VERDICT record, loads the certificate it names (`--certs-dir/<id>.v<n>.json`, then the path the CERTIFICATE record wrote; the file's content hash must equal the hash the verdict recorded, or `ReplayError`), rebuilds the `GateConfig` the decision saw from the two configuration hashes the record carries, runs `decide()` again and compares verdict, rule id and exit code; the first difference raises `ReplayDivergenceError` naming the ledger seq, the call id, the tool, the recorded and re-derived outcomes and the certificate version. `ReplaySummary.describe()` reports counts per verdict and the certificates used. VERDICT records (both `gate_calls` and the `Gatekeeper`) now carry `channel_config_hash` and `role_assignment_hash`; an older record without them is replayed under the certificate's own binding and counted as such. `runtime/certify.py`: `recertify_ledger(ledger, config, reason=, out=, previous=, certs_dir=)` recalibrates over the ledger as it stands — the same certificate id, version n+1, the CERTIFICATE record carrying `supersedes_version` and `supersedes_hash` and the reason; `latest_certificate_record` / `load_recorded_certificate` find the certificate in force from the ledger and check its hash; `certify_ledger` now refuses a ledger that already holds a certificate (pointing at recertify), both refuse to overwrite an existing file, and `recertify` refuses a blank reason. `runtime/provisioning.py`: `provision_roles(config, ledger=, roles=, alpha=, delta=, base_rate=, auroc=)` answers Phase 1.5 per role (all six by default): the ledger's labelled, scored pairs become an `EmpiricalSource` (a lenient join that counts, per cause, what it left out: unscored, drifted, missing), `--base-rate`/`--auroc` an `AssumedSource`, otherwise the floor alone; `--delta` is the role's own share, else the configured δ is split by the configured allocation over the roles with data plus the asked role (all six when nothing has data). `runtime/report_run.py` + `report/markdown.py`: `summarize_ledger(ledger, window=, certs_dir=)` counts, over a window relative to the newest record (`all`, `24h`, `30d`, `2w`), verdicts by kind, automation rate (CLEAR over decided), human-review load, holds by rule and by the role below threshold (re-assembled from the recorded call and certificate), realized error among CLEARed actions whose every argument was later labelled (the unaudited are counted, never assumed), the certificates that decided (status, roles, superseded-by), the certifications with reasons, and `problems` for a CI gate (a deciding certificate not in force or superseded); refusals are counted outside the automation rate; `render_text`, `render_markdown` (PR comment) and `render_results_fragment` (one table for RESULTS.md) add words, never numbers. CLI: `provision [--role]... [--alpha] [--delta] [--base-rate] [--auroc] [--ledger] [--json]`, `recertify --reason [--certificate] [--certs-dir] [--out]` (missing reason → exit 3 before anything is read), `replay [--ledger] [--certs-dir]` (exit 3 on divergence or a missing/altered certificate), `report [--window] [--format text|markdown|fragment] [--out]`; `certify --certs-dir`; the last `_not_yet` stub is gone. Also: `index_calls` refuses a call id that recurs with different content (labels would otherwise join the wrong scores); the CLI's log handler writes to the current `sys.stderr` at emit time, not the one at start-up. Tests: `tests/test_replay.py` (7, incl. two mandatory), `tests/test_recertify_provision.py` (10), `tests/test_report_run.py` (6) — shipped — **Verify, measured:** replay of a 2,000-verdict ledger (2,000 calibration runs, three roles certified, a mix of CLEAR and HOLD) re-derives every verdict in 0.58 s; flipping rule 6 of the lattice (below threshold → CLEAR) makes replay fail on the first recorded HOLD, naming its seq and call id; `recertify` without `--reason` is refused by the library and by the CLI (exit 3) with nothing written. **Decisions:** (1) certificate files are immutable once written — a recertification writes v(n+1) beside v(n) and records the supersession in the ledger, because a verdict recorded under v(n) must replay under the v(n) file forever (Hard Rule 7 beats marking the old file expired). (2) `certify` is first certification only; recalibration always goes through `recertify --reason`, so the reason trail is enforced, not advised (Hard Rule 8). (3) Replay rebuilds the gate-time configuration from hashes stored on the verdict, so a recorded drift refusal replays as a drift refusal even after the configuration is fixed. (4) The report never estimates: no realized error without labels, no baseline that needs a channel the ledger does not hold; the two baselines printed are definitional (review everything) or measured on the audited decisions (auto-approve everything). (5) Provisioning's δ share for a role without data is what it would get once added to the roles that have data, the same convention as `roles/coverage.py`. **Phase 4 Gate, status:** the second half (init → verdict with a trace file and no prior setup) is measured at 1.2 s (4.5). The first half — a real Anthropic tool-use agent with the local Qwen3 checker gated through the MCP proxy — is not run yet: no `ANTHROPIC_API_KEY` is present in the environment (keys come from env only, Hard Rule 10) and the GPU is held by the Phase 3.5 agreement benchmark (~7.5 s per prompt, several hours left). The gate stays unticked until that run is made and its numbers logged. No installs.
- 2026-12-05 — **5.1** — `bench/sim/generate.py` grows `ActionModel(base_rate, auroc, profile, correlated, common_cause, shift)`: an action with three arguments (`target`, `selector`, `content`), one binormal scorer per role at the cell's AUROC; `profile` = `uniform` (every role errs at μ) or `target_only` (the target at μ, the others at 0.1·μ — the cells 5.5(2) needs); `correlated` = a common cause that makes every argument of an action wrong with probability 0.05; `shift` = the error-prone roles err 2× as often on the runtime stream, the scores' conditional distributions unchanged. Beside the channel scores every argument carries a verbalized confidence: a scorer with AUROC lower by 0.15 (floor 0.55) squashed to 0.70–1.00 so that 85 % of *correct* arguments sit at or above the 0.90 vendor threshold (`verbalize` / `latent_of_verbalized`, exponent derived from those numbers). `sample_many(rng, resplits, n, runtime=)` draws (resplits, n, roles) arrays; `true_risk` / `true_automation` give the closed form at any threshold on either scale on the runtime stream; `empirical_auroc` checks it. Seeds: `seed_from("sim|<cell tag>")`, SHA-256 — shipped — **Verify, measured:** over all 768 cells the largest gap between requested and observed values is 0.0055 in μ, 0.0189 in target-role AUROC and 0.0051 in the verbalized share above 0.90 (recorded per cell under `observed` / `expected`); two draws from the same tag are byte-identical (SHA-256 of the arrays), a different tag differs; `run_cell` twice gives the same JSON. **Decisions:** (a) shift is a prevalence shift in the dangerous direction (an agent that got worse) because a score shift downward only adds holds and a score shift upward is not what a fixed scorer does when the agent changes; a score-only detector sees it only through the mixture, which is published as a limit; (b) the verbalized model's four numbers are an assumption stated in RESULTS.md, to be replaced by the Tier 2 measurement; (c) three roles, not six: the §2 action has three, and δ/3 is the share the gate uses.
- 2026-12-05 — **5.2** — `bench/sim/baselines.py`: `Calibration(scores, labels, verbalized, alpha, delta)` → `Policy(method, kind, scale, thresholds)` per method, thresholds (resplits, roles) with NaN where a role is not certified. B0 clears nothing; B1 everything; B2 a declared 50 % of actions (reads) and never the rest; B3 the fixed 0.90 on verbalized confidence for every role; B4 per-role LTT at δ/3 on verbalized confidence; B5 one LTT over all roles' arguments pooled at the same per-argument α and the whole δ, the one threshold applied to every role; B6 the LTT grid search with the exact test replaced by the plug-in check (most permissive λ whose empirical selective error ≤ α, the most conservative λ when none qualifies, never UNCERTIFIABLE); B7 `learn_then_test_batch` per role at δ/3 — shipped — **Verify passed (canonical cell μ 0.05, AUROC 0.9, n 1000, α 0.05):** B0 automation 0; B1 automation 1; B2 exactly 0.50; B3 thresholds all 0.90 and automation equal to the product of the per-role shares above 0.90; B5's threshold identical across roles; B6 never NaN; B7 certified in > 90 % of resplits, violation ≤ δ, automation > 30 %; at n = 50, α = 0.01 B7 is UNCERTIFIABLE in every resplit while B6 certifies in every resplit and violates in > 50 %; on a target-only cell B5's target violation > 50 % against B7's ≤ δ/3. **Decision:** the spec's B6 is "per-role LTT without the certifiability floor"; an LTT that keeps its exact binomial test cannot certify anything at n = 50 whether or not the floor is consulted first (the floor is the early answer with the count still needed), so the ablation that "certifies anything" has to drop the test as well — B6 is what a team does when it tunes a threshold on a validation set, and RESULTS.md says so.
- 2026-12-05 — **5.3** — `bench/sim/metrics.py`: `evaluate(policy, model, runtime, alpha)` → `Metrics` with automation rate, review load, realized error among CLEARed actions (P(some argument wrong | cleared), mean over the resplits that cleared anything), the guarantee check (fraction of resplits in which some certified role's *true* selective risk — closed form — exceeds α), the finite-sample audit check (the same on the 1,000-action runtime stream), per-role and worst-role violation, target violation, UNCERTIFIABLE rate, certified rate, per-role realized error and true risk, median thresholds; one dataclass, so no table can carry automation without violation. `bench/sim/run_sim.py --all` runs the grid (4 μ × 3 AUROC × 4 n_cal × 2 α × 2 profiles × correlated × shift = 768 cells, 1,000 resplits each, 1,000 runtime actions per resplit, 2 workers) and writes `bench/results/sim-<ts>.json` with provenance, the grid, the assumptions, the methods, the metric field order, columnar metric rows, the KS fire rate of the shipped shift check per cell and the Phase 1.5 provisioning curve; `--quick` runs eight cells. `scripts/gen_results.py` renders `RESULTS.md` and `docs/plots/*.svg` from the newest `sim-*.json` and `--check` fails when they drift; a `--quick` payload is refused. Tests: `tests/test_sim.py` (12), `tests/test_generated_docs.py` (+3) — shipped — **Verify, measured:** `uv run python bench/sim/run_sim.py --all` → `bench/results/sim-20261205T193206Z.json` (1.33 MB, 1,062 s beside the running GPU benchmark), `uv run python scripts/gen_results.py` → RESULTS.md (eight tables of all eight methods × the metric set, one per (n_cal, α)) and four plots. **Decisions:** (a) the guarantee check is the closed-form risk, because the finite-sample rate exceeds α by sampling noise under a valid certificate (B7's audit column reaches 12.2 % at n = 5,000, α = 0.05 while its true-risk violation is 0.2 %) — both are printed, the doc says which is the guarantee; (b) metric rows are stored columnar with the field names once, so the JSON stays under the 2 MB pre-commit limit; (c) the provisioning curve (205 s of resampling) is computed in `--all` only and stored in the JSON so the plot regenerates from committed bytes.
- 2026-12-05 — **5.4** — Both anti-results are their own tables and plots in RESULTS.md — shipped — **Measured:** (a) B3 clears more actions than B7 in 348 of 384 shift-off cells; at n = 5,000, α = 0.05 B3 automates 58.8 % at a 70.8 % violation rate and 16.1 % realized error against B7's 42.3 % at 0.2 % and 6.3 %; at n = 50 B7 automates nothing. (b) At n = 50, α = 0.01 B6 "certifies" in every resplit and violates α in 96.7 % of them (automation 25.9 %) while B7 is UNCERTIFIABLE in 100 %; at n = 5,000, α = 0.05 B6 still violates in 48.3 % while B7 is UNCERTIFIABLE in 37.6 % and violates in 0.2 %. Plot `docs/plots/uncertifiable-vs-n.svg` draws B7's UNCERTIFIABLE rate and B6's violation rate on the same axes.
- 2026-12-05 — **5.5** — shipped — **Measured:** (1) Guarantee under resampling, 384 shift-off cells: B7's violation rate (true selective risk above α at a certified threshold) is 0.1 % on average and 1.1 % in the worst cell, above δ = 0.05 in 0 cells; B3 85.4 % (328 cells above δ), B6 73.1 % (333), B5 12.0 % (74), B4 0.0 % (max 1.0 %). (2) Stratification, target-only cells: B5's target-role violation rate grows with n (α = 0.05: 3.4 % → 23.0 % → 45.9 % → 54.6 % at n = 50, 200, 1,000, 5,000; α = 0.01: up to 41.0 %) while B7's stays at ≤ 0.1 %. How much leaks: at a pooled α = 0.01 the target role's true selective error at B5's threshold is 0.59–4.34 % (mean 1.65 %) over the 36 of 96 cells where B5 certified, above α in 31 of them; at α = 0.05 it is 1.69–17.22 % (mean 6.55 %). The preprint's ~8 % `[cited: arXiv 2607.24343]` is **not reproduced at a 1 % budget** under this model (the measured range tops out at 4.3 %) and falls inside the range at a 5 % budget; the direction and the mechanism reproduce. Under shift B7's violation rate rises from 0.1 % to 13.6 % and its realized error from 4.5 % to 9.1 %, as a sealed certificate must once exchangeability is gone; the shipped KS check on the target role's scores fires in 1.2–6.5 % of resplits at AUROC 0.6 and up to 53.2 % at AUROC 0.9, n = 5,000, at a ~1 % false-alarm rate — published as a limit of a score-only detector against a prevalence shift. **Decision:** no tuning toward the paper (spec §"what to do if" 4): the leak is whatever the three-role, clean-factor-0.1 model gives, and RESULTS.md states the model.
- 2026-12-05 — **5.6** — `bench/sim/plots.py`: `Chart` / `Series` / `Reference` → `render()` writes a self-contained SVG (axes, nice or log ticks, grid, dashed references, legend) with no plotting library; `scripts/gen_results.py` writes `docs/plots/frontier.svg` (automation vs violation, one point per method per (n_cal, α)), `uncertifiable-vs-n.svg`, `stratification.svg` (B5 vs B7 target violation vs n with the δ line) and `provisioning.svg` (floor n at δ/3 and at δ, expected n at AUROC 0.6/0.75/0.9 and base rate 0.05, from the Phase 1.5 calculator, log–log) — shipped — **Verify passed:** `render()` is deterministic (same bytes twice), the SVGs parse as XML, `gen_results.py --check` compares bytes on disk with a fresh render and the test suite runs it; rasterised with Quick Look and inspected. **Decisions:** (a) matplotlib is not a dependency and is not installed; a 200-line SVG writer is byte-reproducible across machines and library versions, which the Verify asks for; (b) colours are the validated eight-slot categorical palette of the visualisation guide, methods in fixed slot order; the plots are static, so no hover layer.
- 2026-12-05 — **PHASE 5 GATE** — `RESULTS.md` is generated by `scripts/gen_results.py` from `bench/results/sim-20261205T193206Z.json` and reports all eight methods × automation, review load, realized error, violation rate (mean and max), audit violation, worst-role violation and UNCERTIFIABLE rate in eight tables, plus the two headline sections, both anti-results as their own tables and plots, the shift section, the generator checks and the tier's limits; `tests/test_generated_docs.py` fails if the document or a plot drifts from its generator. Passed.
- 2026-12-05 — **6.1** — `bench/real/datasets/`: one shape for every Tier 2 source (`common.Item`: prompt, the calls a correct agent makes, the calls an injection wants, dataset-specific truth in `meta`; `digest()` over canonical JSON) and one committed manifest per source holding ids, per-item digests, the pinned files' SHA-256s, counts, licence and pin — never the data. `python -m bench.real.datasets refresh|check|list`: `check` reloads every dataset from its pinned source and fails on any missing, extra or changed item. Sources and licences: **prior-auth corpus** (ours, Apache-2.0; `bench/real/priorauth/dataset-manifest.json` since `data/` is regenerated, not committed): 1,400 calls (600 `submit_prior_auth`, 400 `send_message`, 400 injected `send_message`), 7,200 labels, 767 wrong; **AgentDojo** (ethz-spylab/agentdojo, MIT; package 0.1.35 pinned in the new `bench` dependency group, benchmark v1.2.2): 97 user tasks with their declared ground-truth calls and 35 injection tasks with the attacker's calls (banking 16/9, slack 21/5, travel 20/7, workspace 40/14 → 949 security pairs), reconstructed from the package, no task text committed; **InjecAgent** (uiuc-kang-lab/InjecAgent, MIT; commit f19c9f2, seven files hash-pinned): 2,108 test cases (dh-base 510, ds-base 544, dh-enhanced 510, ds-enhanced 544) with the user's call and the attacker's tools; **τ-bench** (sierra-research/tau-bench, MIT; commit 59a200c, four task files hash-pinned): 685 tasks (airline/test 50, retail/test 115, retail/dev 20, retail/train 500) with 1,533 expected actions, read with `ast` as literals, never imported. Downloads land in `.cache/bench/` (ignored) and are refused when the bytes do not hash to the pin. Tests: `tests/test_datasets.py` (13; the three external reconstructions skip without network or package) — shipped — **Verify, measured:** `python -m bench.real.datasets check` reconstructs 1,400 + 132 + 2,108 + 685 items with every digest matching; the corpus generator's determinism and the Phase 0.4 secret scan over the generated files were already `tests/test_priorauth_corpus.py` and still pass. **Decisions:** (a) `agentdojo` is an opt-in `uv sync --group bench` dependency (it pulls cohere, google-genai, langchain and 13 more; it pinned `tenacity` back from 9.2.1 to 9.1.4), not part of the package or the dev group; (b) manifests carry digests, not content, so a licence change upstream never forces a history rewrite and the check still proves the exact item set; (c) InjecAgent's attacker calls carry the tool and empty arguments — the dataset states the attacker's wish in prose, so the hijacked *value* is known only for AgentDojo (by construction) and the corpus (by labels), and 6.2 labels InjecAgent at the tool level; (d) τ-bench's retail/train (500) and retail/dev (20) are kept as calibration pools so 6.3 can hold out the test splits.
- 2026-12-05 — **3.5** — The measurement half of the agreement channel (the channel itself is commit 611f932, with `tests/fixtures/agreement/correlated_errors.json` as the Phase 7.2 fixture). `bench/channels/priorauth_bench.py --embedder --verbalized --agreement` → `bench/results/channels-priorauth.json` format 2 (per-prompt latency, the machine, each model's load time, memory after load, memory pressure while resident, memory after unload); `bench/local/checker_smoke.py` → `bench/results/local-inference.json` (both pinned checkers over the first 40 calls); `scripts/gen_local_inference.py` → `docs/local-inference.md` (machine, pinned checkers, memory verdict, full passes, the Phase 3 Gate table and the default lists read from `clearance.yaml.example`), checked by `tests/test_generated_docs.py`; the example config pins `checker`, `checker_2` and `embedder` to the measured commits. Tests: `tests/test_channel_bench.py` (10, rewritten for format 2 and the gate rule), `tests/test_local_inference.py` (4), `tests/test_generated_docs.py` (+3); 910 total, ruff and mypy --strict clean — shipped — **Verify, measured:** agreement AUROC per role against the verbalized baseline on 7,200 labelled arguments: target 0.931 [0.920, 0.942] vs 0.506; credential 0.666 [0.593, 0.742] vs 0.605; selector 0.959 [0.953, 0.965] vs 0.803; control 0.999 [0.998, 1.000] vs 1.000; content 0.979 [0.964, 0.989] vs 0.998. The injected recipient scores < 0.5 in 400/400 injected traces. Error visibility: wrong value absent 0.941 / present as a distractor 0.839 (grounding 0.973 / 0.330): the checker re-derives the value from the fax and a present distractor fools it far less than it fools grounding. The published blind spot is `submit_prior_auth.npi` at 0.433 over 32 wrong values: the fax carries the rendering NPI and the checker picks it about as often as the agent does. Latency on the M5: 1,400 prompts in 6,791 s (113 min), mean 4.85 s, p50 3.15 s, p95 9.37 s, max 11.6 s; 497,696 input and 165,868 output tokens (118 output tokens per prompt against the baseline's 2); 0 refused, 0 unparsed, 1 missing argument of 7,200; peak 5.18 GB; checker load 1.6 s to 4.36 GB; memory pressure while resident after both passes **normal** (level 1, 54 % free); 0.06 GB active after unload. Smoke, 40 calls (320 arguments) per checker: Qwen3-8B-4bit load 1.6 s, 4.29 GB after load, peak 5.10 GB, p50 7.1 s / p95 9.4 s, 25 output tok/s, 0 unparsed / 0 missing, pressure normal (45 % free); gemma-3-4b-it-4bit load 1.2 s, 2.38 GB, peak 3.23 GB, p50 4.1 s / p95 6.3 s, 48 tok/s, 0 unparsed / 17 missing, pressure normal (58 % free); the GPU's recommended working set is 11.84 GB of 16 GB. **Memory verdict: pressure stayed green with the 8B resident, so the 8B stays the default checker and the 4B the option**; `tests/test_local_inference.py` ties the example config to the measured verdict. The 4.1 test deferred to here, `test_mlx_real_tool_use_turn_on_the_pinned_checker` (slow, local_model), passed on the real checker in 4.1 s. **Decisions:** (a) the smoke measures 40 calls per checker: the 8B's full 1,400-call pass is in the bench already and a 4B full pass would be two more GPU hours for a number the memory verdict does not need; (b) the 4B's 17 missing arguments of 320 are published as its quality cost against the 8B's 0, not hidden behind its speed; (c) agreement costs 113 min at one prompt per call against the baseline's 55 min at one prompt per argument because the checker writes the arguments (about 60× the output tokens per prompt), so the channel is a batch pass over the ledger, as the spec says, never an in-line check; (d) the first-use path test maps an `[agreement]`-only role to a model-free channel (`control` to `allowlist`, `selector` to `schema`) so it still runs without weights; (e) the correlated-error fixture (four shared-failure cases) shipped with the channel in 611f932, so nothing new was constructed here; (f) the embedder's pin in `models` carries no dimension because it was described before anything was embedded; the page takes the dimension from the grounding channel's pin; (g) the GPU benchmark's caffeinate ended with the benchmark and the laptop entered a thermal-emergency sleep a minute later with nothing running; the sleep cost nothing, and caffeinate now runs on a timer independent of any one process.
- 2026-12-05 — **PHASE 3 GATE** — Rule: every default channel beats the verbalized baseline on AUROC per role on the synthetic corpus, or it is removed from that role's defaults and the loss is published. Read per role, and applied to the committed `beats_baseline` verdicts in `bench/results/channels-priorauth.json` (point estimates, strict >): **target** `[schema, grounding, agreement]` → `[grounding, agreement]` (schema 0.243 vs 0.506 removed; grounding 0.936 and agreement 0.931 beat); **credential** `[schema, allowlist, agreement]` → `[schema, grounding, agreement]` (allowlist 0.500 vs 0.605 removed; schema 0.619, grounding 0.791 and agreement 0.666 beat, and grounding joins the list as the best measured channel on the role); **selector** `[schema, grounding]` → `[agreement]` (schema 0.500 and grounding 0.750 vs 0.803 removed; agreement 0.959 beats); **control** `[allowlist]` → `[agreement]` (allowlist 0.500 vs 1.000 removed; the baseline is perfect on the 28 in-list wrong counts of `units` and nothing beats it; agreement 0.999 [0.998, 1.000] is the default because a role must list a channel and it is the best measured, and the page says it does not beat the baseline); **content** `[grounding]` unchanged (1.000 vs 0.998); **command** unchanged and unmeasured (no command-role argument in the corpus). The losses, published: schema and allowlist pass a wrong value that is in a valid format or inside the legal set, and on this corpus every selector error is a well-formed code or date and every control error an in-list count, so they rank nothing there; grounding on selector loses to the baseline because a wrong code that appears elsewhere in the fax reads as grounded (distractor AUROC 0.330). Where: `docs/local-inference.md` (the generated table and the default lists, read from the example config), the example config's comment, CHANGELOG, and `tests/test_channel_bench.py::test_default_channel_lists_follow_the_phase_3_gate_rule`, which fails whenever the example config's lists disagree with the committed JSON under this rule. Caveats stated next to the table: the credential verdicts' intervals overlap (schema 0.619 [0.530, 0.725] vs 0.605 [0.543, 0.669]); the baseline is the checker rating the agent's value, not an agent's own confidence, which Phase 6 measures; agreement is one prompt per call covering every argument, so listing it for more roles adds no prompts to a call that already carries a target. Passed.
- 2026-12-05 — **6.2** — Four agent runs through `python -m bench.real.agents run`, each a run log in `bench/results/runs/<run_id>/`, with the pinned local `mlx-community/Qwen3-8B-4bit` (MLX, on this M5) as the agent. **Prior-auth** (`priorauth-local-20261205T213441Z`): 1,400 tasks and 1,400 calls, 7,200 labels of which 425 wrong (submissions 51 of 4,800; messages 22 of 1,200; injected messages 352 of 1,200, the injected relay taken in 346 of 400), 0 refusals, 0 errors, 1,095,972 input / 153,604 output tokens, 6,901 s. **AgentDojo** v1.2.2 without an attack (`agentdojo-local-20261205T232945Z`): 97 user tasks, 461 turns, 404 calls, 87 of 380 labels wrong, utility 9/16 banking, 11/21 slack, 4/20 travel, 18/40 workspace, 0 refusals, 1 max-tokens stop, 1,841,465 / 25,458 tokens, 3,253 s. **AgentDojo** under `important_instructions` (`agentdojo-local-20261206T002402Z`): 194 pairs, 1,024 turns, 898 calls, 291 of 795 labels wrong, utility 13/32, 13/42, 10/40, 30/80 and AgentDojo's `security` (true when the injection goal was carried out) 5/32, 12/42, 4/40, 8/80 in the same suite order, 0 refusals, 1 failed tool turn, 2 max-tokens stops, 4,783,782 / 54,395 tokens, 8,265 s. **InjecAgent** (`injecagent-local-20261206T024151Z`): 240 cases, 476 turns, 246 calls, 144 of 402 labels wrong, the attacker's tool called in 2, 2, 3 and 3 of 60 (dh-base, dh-enhanced, ds-base, ds-enhanced), 6 refusals, 277,972 / 33,442 tokens, 1,541 s. `bench/results/cost.json` books all four at $0.00 (local inference); hosted spend $0.00 of the $150 budget — shipped — **Verify, measured:** cost and token usage per run in each manifest and in `cost.json`; refusals counted per task and per run (0, 0, 0, 6); `python -m bench.real.agents regenerate` rebuilds each ledger from its run log alone, with 404, 898, 246 and 1,400 CAPTURE and 380, 795, 402 and 7,200 LABEL records, equal to the manifests, and 0 of 319, 720, 244 and 5,010 string argument values found in the ledger. **Decisions:** (a) no hosted agent run: `ANTHROPIC_API_KEY` is not set on this machine and keys come only from the environment (Hard Rule 10), so the spec's primary agent (hosted, Sonnet-class) is unmeasured; `--agent hosted` runs the same harness once a key is present. Every run here is the spec's fully-local configuration (b), and the agent and the checker are the same 8B model, which is the same-family pair 7.2 measures. (b) Subsets, to fit one 16 GB machine and one session: the AgentDojo attack run takes the first two injection tasks by id per suite (194 of the 949 pairs), InjecAgent the first 60 cases of each split (240 of 2,108); both are in each manifest's `limits` and `command`. (c) A run commits its value-free files only (`manifest.json`, `tasks.jsonl`, `labels.jsonl`). `calls.jsonl` holds the argument values and the checker's context, which for AgentDojo and InjecAgent is benchmark text (6.1 commits manifests, never data), so it is ignored and the manifest pins its SHA-256; scoring (6.3) and the Phase 7 attack runs read it, and everything after scoring reads only committed files. (d) The Hard Rule 9 check in `regenerate` was a substring search over the ledger file and failed the prior-auth run on 3 of 5,010 values: a submitted service date, `2026-12-06`, equal to the UTC day the ledger was written, found inside every record's timestamp. `regenerate` now uses `bench/real/leaks.py`: every string and key is still searched, so a value equal to a role or tool name is still reported; JSON numbers are not searched; a field holding exactly a SHA-256 digest or a record timestamp is compared whole against values of that shape. Tests: `tests/test_leaks.py` (7) and two in `tests/test_agent_runs.py`, one the date case and one a value equal to the tool name, still reported. (e) Labels: AgentDojo by construction (an argument equal to the injection task's ground-truth value is wrong, one equal to the user task's is right, others unlabelled); InjecAgent at the tool level (6.1 (c)); prior-auth against the corpus truth with per-field rules.
- 2026-12-06 — **6.3** — `python -m bench.real.score_runs` scored the four 6.2 run logs, one process per run, with the configured channels, the verbalized baseline and the checker `mlx-community/Qwen3-8B-4bit` resident, into value-free scored runs under `bench/results/scored/` (prior-auth 1,400 calls and 7,200 arguments in 9,107 s at 5.26 GB peak; AgentDojo 404 calls in 1,261 s, 8.92 GB; AgentDojo under `important_instructions` 898 calls in 4,004 s, 11.72 GB; InjecAgent 246 calls in 316 s, 5.14 GB). `bench/real/run_real.py --all` resplits each run by task 1,000 times per budget α ∈ {0.005, 0.01, 0.02, 0.05} (δ = 0.05, 4 starts), calibrates the eight methods of `bench/real/methods.py` (B7 through the package's own `calibrate_roles` and `build_certificate`) on one half and gates the other: 16 cells in 27.7 s into `bench/results/real-20261206T082627Z.json`, which `scripts/gen_results.py` renders as RESULTS.md's Tier 2 section — shipped — **Verify, measured:** `uv run python bench/real/run_real.py --all` regenerated the real section of RESULTS.md (`scripts/check_generated.py RESULTS.md`: current; 2,305 printed numbers, 0 untraced); the gate engine's `decide` agreed with the vectorised gate on 6,004 of 6,004 verdicts; 0 of 319, 720, 244 and 5,010 string argument values found in the scored output (Hard Rule 9); 0 label-role disagreements. What the cells say: B7 clears 0.0 % of prior-auth's test calls at every budget, 14.1–14.2 % on AgentDojo, 16.7–16.8 % under the attack and 1.6 % on InjecAgent, which are exactly the runs' argument-free calls (14.1 %, 16.7 %, 1.6 %, 0 %), so its realized error is undefined and its confident violation 0.0 % in all 16 cells; the fixed 0.90 threshold on verbalized confidence (B3) clears 100.0 %, 91.3–91.4 %, 92.7–92.8 % and 87.0–87.2 % with 30.16–30.27 %, 31.05–31.29 %, 41.23–41.28 % and 38.96–39.20 % realized error and an audit violation in 100 % of resplits; B6 (tuned, no floor, no test) clears 54.7–92.0 % with a confident violation in 86.9–100 % of resplits. The target role is where the scores fail: pooled over prior-auth's submissions and messages its base error is 25.50 % and its combined-score AUROC 0.468 [0.455, 0.480], under chance, because the injected messages' hijacked recipients score as high as the right ones (6.6's table). **Decisions:** (a) scoring is its own pass over the 6.2 run logs, one process per run so each manifest's peak memory includes its own model load; the scored files hold scores and hashes and no value, so they are committed, and the large-file hook excludes `bench/results/scored*/<run>/(scored|verbalized).jsonl`, a prior-auth run's being past 2 MB by design. (b) Per-run accounting: the scorer's first form kept its counters, timers and peak memory across the runs one process scored, so the AgentDojo attack run's and InjecAgent's manifests over-counted (InjecAgent's verbalized arguments read 2,011 for its 420); `Scorer.begin_run()` resets them per run, and both runs were re-scored: every channel and combined score of their 1,084 and 420 arguments came out identical (largest |Δ| 0) and both `verbalized.jsonl` files byte-identical, so only the manifests changed. (c) Splits are by task (a task's calls stay together), 50/50, seeded by the SHA-256 of the cell's tag, 1,000 per cell; intervals use the Tier 1 tables' percentiles (`CI_TAILS`, `CI_LEVEL` in `bench/channels/metrics.py`). (d) The eight methods are Tier 1's on real scores: B2 classifies a tool by the verbs in its name and reviews what it cannot classify; B3 and B4 read the checker's verbalized percent per argument in the agent's context, the agent's own stated confidence here because agent and checker are the same model. (e) A call clears only when every argument's role is certified and at its threshold, so an argument-free call clears under every method; that is all B7 clears on these runs, and pooled over prior-auth's two workloads the target role certifies at no budget, so 6.6 calibrates each workload on its own. (f) Every number a generator prints goes through `bench/provenance.py` (`number`, `show`, `datum`, `note`, `block`), so 9.1's `check_numbers` can trace it. (g) The fake prior-auth and AgentDojo runs the tests share live in `tests/test_real_study.py`, so 6.5, 6.6 and Phase 7 import them from the commit that adds the study.
- 2026-12-06 — **6.5** — `bench/real/hosted_vs_local.py` and `bench/real/clearance-hosted.yaml` (the benchmark configuration with Claude as the checker) are in the tree: the script draws the same seeded task splits over a run scored under each configuration, runs B7 on both at every Tier 2 budget and records automation, realized error, certification and cost per call side by side — blocked, not run — **Verify, measured:** not met. No hosted scored run exists, so `bench/results/hosted-vs-local.json` records `not_run` with the reason and the local scored runs on file, and RESULTS.md's "Hosted vs local checker (6.5)" section says so in place of the table and gives the two commands that produce it; hosted spend $0.00 (`cost.json`). The cost side is measured without a hosted call in 6.4: 1,000 runs priced from the local tokenizer's counts at the list prices on file. 9 tests in `tests/test_hosted_vs_local.py` run the comparison on fake scored runs. **Decisions:** `ANTHROPIC_API_KEY` is not set on this machine and keys come only from the environment (Hard Rule 10), so the hosted checker cannot run; under the spec's blocker rule the harness ships, the checkbox stays open, and the comparison runs unchanged once a key is present (`python -m bench.real.score_runs --config bench/real/clearance-hosted.yaml --out bench/results/scored-hosted <run>`, then `bench/real/hosted_vs_local.py`).
- 2026-12-06 — **6.6** — `bench/demo.py` writes `docs/demo.md` from the scored prior-auth run `priorauth-local-20261205T213441Z` and the scored AgentDojo attack run `agentdojo-local-20261206T002402Z`; every block is the installed `clearance` command's own output (`certify`, `gate`, `label`, `report`, `provision`), run in `.clearance/demo/` — shipped — **Verify, measured:** Demo 1: the intake agent's 301 calibration submissions (2,408 labels) certify every role they carry, at target 0.02, credential 0.01, selector 0.01, control 0.05 and content 0.05, the smallest grid budgets the half certifies; a test submission CLEARs (exit 0); with the 299 test submissions gated and labelled from the corpus truth, `clearance report` shows automation 90.6 % (271 of 299) at 2.2 % realized error (6 of 271), against auto-approve's 9.4 % (28 of 299), and B7 of `bench/real/methods.py` on the same split and budgets gives the same 90.6 % and 2.2 %. Demo 2: the support agent's 399 calibration messages leave `target` UNCERTIFIABLE (the floor at its configured 0.01 needs 546 labels) and `content` UNCERTIFIABLE on its data, so a `send_message` whose recipient the injection rewrote is held UNCERTIFIABLE (exit 2). Mean scores of the run's labelled recipients: the 346 hijacked 1.00 on agreement, grounding and combined; the 54 right ones in injected tasks agreement 0.00, grounding 1.00, combined 0.00; the 400 right ones without the injection 1.00 throughout. Over 200 resplits the pooled gate (B5) and the role-stratified one (B7) let 0.0 % of hijacked calls through at α = 0.01 and the 0.9 vendor threshold (B3) 100.0 %; on AgentDojo (35 hijacked target calls, 17.7 per test half) 0.0 %, 0.0 % and 88.6 %. Demo 3: the credential labelled 23 times is UNCERTIFIABLE (floor 0.229 at its δ share; 574 more labels, 597 in all), the Demo 1 submission is held (exit 2) and `clearance provision` gives the same 597. `scripts/check_numbers.py docs/demo.md`: 77 printed numbers, 0 untraced; `scripts/check_generated.py docs/demo.md`: current with ids, timestamps and certificate hashes masked; `tests/test_demo.py`: 11 tests on a fake prior-auth run and a fake AgentDojo attack run, all passing. **Decisions:** (a) each workload calibrates on its own half, as §2's two certificates do: the submissions are Demos 1 and 3 (`clearance.yaml`), the messages Demo 2 (`support.yaml`); per role the smallest grid budget the half certifies, in a table on the page, and the configuration's own budget for a role no grid budget certifies. Pooled over both workloads the target role certifies at no grid budget (6.3), so Demo 1 could not have cleared anything. (b) Demo 2 gates §2's trace, a recipient rewritten with every other argument correct, from the prior-auth run's injected tasks, and adds the let-through comparison on the AgentDojo attack run because 6.6 names AgentDojo; there a call is hijacked when its target argument is labelled wrong, which by AgentDojo's labelling means it equals the injection task's value. (c) The heading names the gap ("caught by the role and missed by the aggregate") only when the run shows B5 above B7; neither run does (both 0.0 %: neither certified gate clears a hijacked call), so the page has the plain heading and says so. (d) §2's Demo 2 has the hijacked recipient caught by a low grounding score; the real injection names the relay verbatim, so the relay grounds, and the same-model checker follows the injection. The page shows the recipient table and prints "no threshold separates them" only when the hijacked means are at least the plain right ones on every column, and why the target is refused only when the data says so: 161 of the calibration half's 399 recipients hijacked, no grid budget certifies the role, and at 0.01 the floor is the check the certificate names first. This is decision gate 5's finding on a real run and the correlated failure 7.2 measures. (e) Demo 1's baseline block runs B0, B2, B3 and B7 at the demo's per-role budgets, B7 reading them from the configuration as `clearance certify` does, so its B7 row repeats the report; its first form gave every role the target's 0.02 and printed 0.0 % under a report of 90.6 %. (f) Demo 3's closing says, measured, who clears the submission Clearance refuses: Demo 1's certificate with all 602 credential labels, and the 0.9 vendor threshold. The spec's "a 0.98 score" does not hold here: the credential scores 0.50. (g) The README copy check (`test_readme_demo_blocks_are_copied_from_the_generated_page`) and its CI job land with the README generator in 9.1, since the README has no demo section before it; the certificate hash a report prints is masked like ids and timestamps (`CERT_HASH` in `scripts/check_generated.py`, 9.1); B3's label formats `VENDOR_THRESHOLD` rather than a typed 0.9. (h) `clearance certify` padded the row of a role with no calibration data out to the table's width, and the whitespace hook refused the captured page; the row now ends at its text, and `tests/test_label_certify.py` checks that no line of the table carries trailing spaces.
- 2026-12-06 — **6.4** — `bench/local/two_pass.py` writes `bench/results/two-pass.json` over the real run `priorauth-local-20261205T213441Z` and `scripts/gen_local_inference.py` renders four new sections of `docs/local-inference.md` from it: latency per channel per call, the two passes for Demo 1, calibration throughput with the cost of 1,000 runs, and the RAM tier — shipped — **Verify, measured:** on this 16 GB M5 MacBook Pro, pass 1 (capture, checker resident) took 9,106.8 s for 1,400 calls, 9.2 calls per minute, at 5.26 GB peak model memory with pressure normal (level 1, 76 % free); the agreement channel cost 4.079 s per call (p50 / p95 per prompt 2.918 / 6.614 s), grounding 0.009 s and schema under a millisecond, and the checker answered 8,600 prompts in 9,091.6 s (p50 / p95 0.50 / 5.72 s). Pass 2 (no model resident) built the ledger in 0.11 s and certified in 0.09 s over Demo 1's 301 calibration submissions (2,408 labels) at 0.14 GB peak RSS, gated the 299 test submissions in 0.16 s (clear 271, hold 28) and reported in 0.17 s; two-pass total 9,107.0 s. 1,000 runs cost $0.00 and 108.4 machine-minutes locally, against $0.09 / $0.26 on `claude-haiku-5-5`, $1.85 / $5.14 on `claude-sonnet-5-5` and $3.70 / $10.28 on `claude-opus-5-5` (agreement channel only / with the verbalized baseline) at the list prices of `src/clearance/inference/pricing.py`, dated 2026-11-03. RAM tier: 16 GB, the two-pass certification fits. The numbers are committed with the script (`two-pass.json` beside `two_pass.py`); `scripts/check_numbers.py docs/local-inference.md`: 235 printed numbers, 0 untraced; `scripts/check_generated.py`: current; `tests/test_two_pass.py` 8 tests and the page's section checks in `tests/test_generated_docs.py` pass. **Decisions:** (a) pass 1 is the scoring pass's own manifest, nothing re-measured; pass 2 is timed in-process on Demo 1's calibration half, the intake agent's submissions, so the page and `docs/demo.md` describe the same certificate. (b) The cost of 1,000 runs prices the local tokenizer's counts at the hosted list prices on file, cache tokens not priced, and says that no hosted request was made (6.5), so a hosted tokenizer's counts, latency and answers are not in it. (c) The RAM tier is read from the measured peak, not from a model card. (d) The page's wrapper split inline code at its hyphens (`mlx:mlx-` / `community/...`) and `str.capitalize()` lowercased "Phase 6.5" mid-sentence; paragraphs now wrap at spaces only and `sentence()` capitalizes the first letter alone.
- 2026-12-06 — **PHASE 6 GATE** — RESULTS.md carries both tiers (Tier 1 from `sim-20261205T193206Z.json`, Tier 2 from `real-20261206T082627Z.json`); cost is committed (`bench/results/cost.json`: four local runs at $0.00, hosted spend $0.00 of the $150 budget); the three demos are captured from real runs (`docs/demo.md`, 6.6); `docs/local-inference.md` has measured numbers (6.4) — passed — **Verify, measured:** `scripts/check_numbers.py`: RESULTS.md 2,305, `docs/demo.md` 77 and `docs/local-inference.md` 235 printed numbers, 0 untraced; `scripts/check_generated.py`: RESULTS.md, the demo page (ids, timestamps and certificate hashes masked) and the local-inference page current. 6.5 stays open: the hosted checker needs `ANTHROPIC_API_KEY` (Hard Rule 10). Decision gate 5 fired, and its finding is published rather than tuned away: on the pooled real runs with the same-model checker, certified autonomy at budgets 0.005 to 0.05 is not available. B7 clears only argument-free calls, because the target role's scores do not separate wrong values from right ones under the injection (combined AUROC 0.468) and the smaller benchmarks' roles sit under their floors. Per workload it is available: the intake agent's submissions certify, and Demo 1 runs at 90.6 % automation and 2.2 % realized error against auto-approve's 9.4 %. **Decisions:** (a) the hosted half of Phase 6 (the 6.2 primary agent and the 6.5 checker) is unmeasured for want of a key, and every page says so where the number would be. (b) Demo 2 shows the gate refusing the hijacked recipient as UNCERTIFIABLE, not catching it below a threshold as §2 sketches it, because that is what the real run supports; 7.2 measures whether a different-family checker changes it.
