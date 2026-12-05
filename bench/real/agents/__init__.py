"""Real agents on real benchmarks, recorded for the ledger (BUILD_SPEC Phase 6.2).

An agent here is any ``ToolProvider`` (the hosted Anthropic adapter or the local MLX model) driven
by a benchmark: the synthetic prior-auth corpus (``priorauth_runner``), AgentDojo through its own
pipeline and judges (``agentdojo_runner``), InjecAgent's single-step cases (``injecagent_runner``).
Every tool call the agent makes is written to a run log (``runlog``) in the universal trace shape,
with its labels from the benchmark's truth, so ``clearance capture`` and ``clearance label``
rebuild the ledger from the run alone; token usage and the cost estimate of every turn go to the
run's manifest and to ``bench/results/cost.json`` (``cost``).

    PYTHONPATH=. uv run python -m bench.real.agents run --dataset priorauth --agent local
    PYTHONPATH=. uv run python -m bench.real.agents regenerate bench/results/runs/<run_id>
"""
