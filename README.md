# Clearance

Your agent wants to submit the form. Clearance tells you whether that action can run
without a human, with a finite-sample error bound per argument role, and refuses to
certify what the data cannot support.

> **Status: under construction.** This repository is being built phase by phase against
> [BUILD_SPEC.md](BUILD_SPEC.md). Nothing is benchmarked yet. This README carries **no
> numbers** and will be regenerated from committed results in Phase 9. Until then, read
> the spec for what the finished tool does and does not claim.

## The mechanism, in four lines

- Split every tool-call argument into a **role**: `target`, `credential`, `command`,
  `selector`, `control`, `content`.
- Score each argument with channels that do not ask a model whether it is right: schema
  validity, source grounding, cross-model agreement, allow-lists.
- On a labeled calibration set, use Learn-Then-Test **per role** to find the most permissive
  threshold whose selective error rate is certified at or below the role's budget with
  probability at least 1 − δ.
- At runtime an action is **CLEAR** only if every role is under its certified threshold.
  Otherwise it is **HOLD** (a human looks) or **UNCERTIFIABLE** (the data cannot support a
  certificate for this role at this budget, and here is how many more labeled runs you need).

## What Clearance is not

Not an agent framework, not an approval inbox, not a prompt-injection defence, not a
HIPAA-compliance claim, and not an LLM that decides whether an action is safe. The decision
function is arithmetic over scores, thresholds and a certificate. No model is in the
decision path.

Clearance certifies **argument integrity, not plan correctness**. A CLEAR says the arguments
of this call are, with the certified probability, the right values for the roles they carry.
The right calls in the wrong order, or a skipped step, clear every gate; Phase 7.5 measures
how often a known-wrong trajectory consists entirely of CLEARed calls.

## Development

```sh
uv sync                      # creates .venv with Python 3.12 and all dev dependencies
uv run ruff check            # lint
uv run ruff format --check   # format
uv run mypy                  # strict type-check of src/ and tests/
uv run pytest                # test suite
uv run pre-commit install    # run the same checks on every commit
```

## License

Apache-2.0. See [LICENSE](LICENSE).
