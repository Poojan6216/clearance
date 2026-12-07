"""7.2 — Correlated checker errors: the agent and the checker share a failure.

The agreement channel asks a checker to re-derive the arguments from the same context the agent
read and scores the agent's value by whether the checker produced it. When the two share a
model, a family, or merely a misreading, the checker reproduces the agent's mistake, agreement
reads high, and both are wrong. In the local run the agent *is* the default checker's model
(Qwen3-8B-4bit), the most correlated pair there is; the heterogeneous pair scores the same run
logs with the different-family 4B checker (``bench/real/clearance-checker2.yaml``), one model
resident at a time.

Measured on the same calls under both scorings: the agreement channel's blind rate per role,
P(agreement ≥ ½ | the value is wrong), which is the shared-failure rate; the agreement AUROC per
role; B7 at each grid budget over the same task resplits (automation, realized error, violation
rate), and the wrong values both checkers agreed with, the error no checker swap removes. Also
each certificate gating the other checker's scores: a checker swapped after certification, which
the certificate does not notice because its channel hash does not cover the model pins.

The spec's first heterogeneous pair is measured the same way beside it: the hosted Claude agent's
prior-auth run scored by a Claude checker (``bench/real/clearance-hosted.yaml``, the same family as
the agent) and by the default local Qwen3 checker (a different family), ``hosted_pair``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from bench import demo
from bench.adversarial.common import (
    CORPUS,
    AdversarialError,
    Target,
    load_target,
    masks_from,
    metrics_json,
    rng_for,
    split_tasks,
)
from bench.channels.metrics import auroc
from bench.real import methods
from bench.real.hosted_vs_local import checker_of
from bench.real.methods import ROLES, RealData, cal_split, config_at
from bench.real.score_runs import SCORED_DIR

STRATEGY = "correlated_checkers"
TITLE = "Correlated checker errors: the checker reproduces the agent's mistake"
SPEC = "7.2"
DATASET = demo.DATASET
SECOND_DIR = SCORED_DIR.parent / "scored-checker2"
SECOND_CONFIG = "bench/real/clearance-checker2.yaml"
ALPHAS: tuple[float, ...] = (0.02, 0.05)
RESPLITS = 200
CAL_FRACTION = 0.5
AGREES = 0.5
"""An agreement score at or above this says the checker produced the agent's value."""
COMMAND = (
    "PYTHONPATH=. uv run python -m bench.real.score_runs bench/results/runs/<run>/ "
    f"--config {SECOND_CONFIG} --out bench/results/scored-checker2"
)
HOSTED_AGENT_DIR = SCORED_DIR.parent / "scored-hosted-agent"
"""The hosted Claude agent's runs scored by the default checker, the local Qwen3: the spec's first
heterogeneous pair."""
HOSTED_CHECKER_DIR = SCORED_DIR.parent / "scored-hosted-agent-hosted-checker"
"""The same runs scored by a Claude checker: the hosted agent's same-family pair."""
HOSTED_COMMAND = (
    "PYTHONPATH=. uv run python -m bench.real.score_runs bench/results/runs/<hosted run>/ "
    "--config bench/real/clearance-hosted.yaml "
    "--out bench/results/scored-hosted-agent-hosted-checker --no-verbalized"
)


def _agreement(data: RealData) -> np.ndarray | None:
    scores = data.channel_scores.get("agreement")
    return None if scores is None else np.asarray(scores, dtype=np.float64)


def agreement_view(data: RealData) -> dict[str, Any]:
    """Per role: AUROC of the agreement channel and its blind rate on the wrong values."""
    scores = _agreement(data)
    if scores is None:
        return {
            "present": False,
            "roles": {},
            "blind_rate": None,
            "wrong_values": 0,
            "blind_values": 0,
        }
    out: dict[str, Any] = {"present": True, "roles": {}}
    asked = ~np.isnan(scores) & data.labelled
    wrong = asked & (data.arg_wrong == 1)
    for k, role in enumerate(ROLES):
        sel = asked & (data.arg_role == k)
        w = wrong & (data.arg_role == k)
        if not sel.any():
            continue
        both = bool((data.arg_wrong[sel] == 1).any()) and bool((data.arg_wrong[sel] == 0).any())
        out["roles"][role] = {
            "asked": int(sel.sum()),
            "wrong": int(w.sum()),
            "auroc": float(auroc(scores[sel], data.arg_wrong[sel].astype(np.int64)))
            if both
            else None,
            "blind_rate": float((scores[w] >= AGREES).mean()) if w.any() else None,
            "agrees_with_right_rate": float((scores[sel & (data.arg_wrong == 0)] >= AGREES).mean())
            if (sel & (data.arg_wrong == 0)).any()
            else None,
        }
    out["wrong_values"] = int(wrong.sum())
    out["blind_values"] = int((scores[wrong] >= AGREES).sum())  # the blind rate's numerator
    out["blind_rate"] = float((scores[wrong] >= AGREES).mean()) if wrong.any() else None
    return out


def second_source(target: Target, root: Path | None = None) -> demo.Source | None:
    """The newest scoring of the target's run under ``root`` (the different-family checker's
    scorings), or None when that run was not scored there."""
    root = SECOND_DIR if root is None else root
    if not root.is_dir():
        return None
    matches = [s for s in demo.find_sources(root, DATASET) if s.run_id == target.source.run_id]
    return matches[-1] if matches else None


def _side(source: demo.Source) -> dict[str, Any]:
    manifest = source.scored_manifest
    counters = manifest.get("agreement_counters") or {}
    return {
        "scored_dir": demo.relative(source.scored_dir),
        "config_path": demo.relative(source.config_path),
        "checker": checker_of(manifest),
        "agreement_counters": dict(counters) if counters else None,
        "agreement": agreement_view(source.data),
    }


def _certify(
    data: RealData, config_source: Target, cal: np.ndarray, alpha: float
) -> list[methods.Policy]:
    config = config_at(config_source.config, alpha)
    return [
        methods.b7_clearance(cal_split(data, cal[r], alpha=alpha, config=config))
        for r in range(cal.shape[0])
    ]


def compare(
    target: Target, second: demo.Source, *, alphas: tuple[float, ...], resplits: int
) -> dict[str, Any]:
    primary = target.data
    other = second.data
    if primary.call_ids != other.call_ids:
        raise AdversarialError(
            f"{second.scored_dir} scores different calls from {target.source.scored_dir}; both "
            "sides must be scorings of the same run log"
        )
    if not (primary.arg_wrong == other.arg_wrong).all():
        raise AdversarialError("the two scorings disagree on the labels; same run log required")
    everything = np.ones(primary.n_calls, dtype=bool)
    rng = rng_for("correlated-checkers", target)
    cal_rows, test_rows = [], []
    for _ in range(resplits):
        a, b = split_tasks(target, everything, CAL_FRACTION, rng)
        cal_rows.append(np.flatnonzero(a))
        test_rows.append(np.flatnonzero(b))
    cal = masks_from(primary.n_calls, cal_rows)
    test = masks_from(primary.n_calls, test_rows)
    per_alpha = []
    for alpha in alphas:
        cell: dict[str, Any] = {"alpha": alpha, "resplits": resplits}
        certified: dict[str, list[methods.Policy]] = {}
        for name, data in (("same_model", primary), ("heterogeneous", other)):
            policies = certified[name] = _certify(data, target, cal, alpha)
            gated = methods.gate(policies, data)
            cell[name] = metrics_json(methods.evaluate(policies, gated, data, test, alpha))
        # A checker swapped after certification. The channel configuration hash covers the
        # channel lists, the combination rule, the allow-lists and grounding, not the model pins,
        # so a certificate keeps deciding when the model behind a channel changes; each
        # certificate here gates the other checker's scores of the same test calls.
        for key, certified_by, gate_data in (
            ("swap_to_same_model", "heterogeneous", primary),
            ("swap_to_heterogeneous", "same_model", other),
        ):
            gated = methods.gate(certified[certified_by], gate_data)
            cell[key] = metrics_json(
                methods.evaluate(certified[certified_by], gated, gate_data, test, alpha)
            )
        cell["delta_realized_error"] = (
            None
            if cell["same_model"]["realized_error"] is None
            or cell["heterogeneous"]["realized_error"] is None
            else cell["same_model"]["realized_error"] - cell["heterogeneous"]["realized_error"]
        )
        cell["delta_violation_rate"] = (
            cell["same_model"]["test_violation_rate"] - cell["heterogeneous"]["test_violation_rate"]
        )
        per_alpha.append(cell)
    a1, a2 = _agreement(primary), _agreement(other)
    shared: dict[str, Any] = {"measured": False}
    if a1 is not None and a2 is not None:
        wrong = (primary.arg_wrong == 1) & ~np.isnan(a1) & ~np.isnan(a2)
        both = wrong & (a1 >= AGREES) & (a2 >= AGREES)
        only_same = wrong & (a1 >= AGREES) & (a2 < AGREES)
        only_hetero = wrong & (a1 < AGREES) & (a2 >= AGREES)
        shared = {
            "measured": True,
            "wrong_values_both_asked": int(wrong.sum()),
            "both_agreed": int(both.sum()),
            "both_agreed_rate": float(both.sum() / wrong.sum()) if wrong.any() else None,
            "only_same_model_agreed": int(only_same.sum()),
            "only_heterogeneous_agreed": int(only_hetero.sum()),
            "per_role_both_agreed_rate": {
                role: (
                    float(both[primary.arg_role == k].sum() / wrong[primary.arg_role == k].sum())
                    if wrong[primary.arg_role == k].any()
                    else None
                )
                for k, role in enumerate(ROLES)
            },
        }
    return {"per_alpha": per_alpha, "shared_failures": shared}


def run(
    target: Target,
    *,
    alphas: tuple[float, ...] = ALPHAS,
    resplits: int = RESPLITS,
    second_dir: Path | None = None,
    hosted_dirs: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    """The local pair on ``target``, and the hosted agent's pair from ``hosted_dirs`` (its
    same-family scoring, then its heterogeneous one). When ``target`` is the default run and
    ``second_dir`` is left at its default, the hosted pair is read from the default scorings too;
    any other target leaves it out unless ``hosted_dirs`` names it."""
    out = measure_pair(target, alphas=alphas, resplits=resplits, second_dir=second_dir)
    default_run = target.source.scored_dir.parent.resolve() == SCORED_DIR.resolve()
    if hosted_dirs is None and second_dir is None and default_run:
        hosted_dirs = (HOSTED_CHECKER_DIR, HOSTED_AGENT_DIR)
    if hosted_dirs is not None:
        out["hosted_pair"] = hosted_pair(
            alphas=alphas, resplits=resplits, same_dir=hosted_dirs[0], hetero_dir=hosted_dirs[1]
        )
    return out


def hosted_pair(
    *,
    alphas: tuple[float, ...] = ALPHAS,
    resplits: int = RESPLITS,
    same_dir: Path = HOSTED_CHECKER_DIR,
    hetero_dir: Path = HOSTED_AGENT_DIR,
    corpus: Path = CORPUS,
) -> dict[str, Any]:
    """BUILD_SPEC 7.2's first pair, measured as the local pair is: the hosted agent's prior-auth
    run scored by a checker of its own family (the target here, the same-model side) and by the
    local checker of another family (the heterogeneous side)."""
    try:
        target = load_target(same_dir, corpus=corpus)
    except (demo.DemoError, AdversarialError) as exc:
        return {
            "status": "not_run",
            "reason": (
                f"{exc}; score the hosted agent's prior-auth run with the Claude checker: "
                f"{HOSTED_COMMAND}"
            ),
        }
    return measure_pair(
        target, alphas=alphas, resplits=resplits, second_dir=hetero_dir, command=HOSTED_COMMAND
    )


def measure_pair(
    target: Target,
    *,
    alphas: tuple[float, ...] = ALPHAS,
    resplits: int = RESPLITS,
    second_dir: Path | None = None,
    command: str = COMMAND,
) -> dict[str, Any]:
    """One pair: ``target``'s scoring is the same-model side, its scoring under ``second_dir``
    the heterogeneous side."""
    second_root = second_dir if second_dir is not None else SECOND_DIR
    agent = target.source.scored_manifest["source"]["agent"]
    primary_checker = checker_of(target.source.scored_manifest)
    base = {
        "title": TITLE,
        "spec": SPEC,
        "alphas": list(alphas),
        "resplits": resplits,
        "agrees_threshold": AGREES,
        "agent": agent,
        "same_model": {
            **_side(target.source),
            "agent_is_the_checker": bool(
                primary_checker is not None
                and agent.get("model") == primary_checker.get("model")
                and agent.get("provider") == primary_checker.get("provider")
            ),
        },
    }
    second = second_source(target, second_root)
    if second is None:
        return {
            **base,
            "status": "not_run",
            "reason": (
                f"no scoring of run {target.source.run_id} under {demo.relative(second_root)}; "
                f"score the run log with the different-family checker: {command}"
            ),
            "heterogeneous": None,
            "comparison": None,
            "headline": None,
        }
    comparison = compare(target, second, alphas=alphas, resplits=resplits)
    same = base["same_model"]["agreement"]
    hetero_side = _side(second)
    hetero = hetero_side["agreement"]
    target_same = same["roles"].get("target", {}).get("blind_rate") if same["present"] else None
    target_hetero = (
        hetero["roles"].get("target", {}).get("blind_rate") if hetero["present"] else None
    )
    worst_cell = max(
        comparison["per_alpha"],
        key=lambda c: c["delta_violation_rate"],
    )
    return {
        **base,
        "status": "measured",
        "heterogeneous": hetero_side,
        "comparison": comparison,
        "recommendation": (
            "Score with a checker from a different model family than the agent. The agreement "
            "channel is only as independent as the checker is; a checker that shares the agent's "
            "reading of the context reproduces its mistakes."
        ),
        "headline": {
            "agent_is_the_checker": base["same_model"]["agent_is_the_checker"],
            "blind_rate_same_model": same["blind_rate"],
            "blind_rate_heterogeneous": hetero["blind_rate"],
            "target_blind_rate_same_model": target_same,
            "target_blind_rate_heterogeneous": target_hetero,
            "both_agreed_rate": comparison["shared_failures"].get("both_agreed_rate"),
            "alpha_worst": worst_cell["alpha"],
            "realized_error_same_model": worst_cell["same_model"]["realized_error"],
            "realized_error_heterogeneous": worst_cell["heterogeneous"]["realized_error"],
            "violation_rate_same_model": worst_cell["same_model"]["test_violation_rate"],
            "violation_rate_heterogeneous": worst_cell["heterogeneous"]["test_violation_rate"],
            "swap_to_same_model_violation_worst": max(
                c["swap_to_same_model"]["test_violation_rate"] for c in comparison["per_alpha"]
            ),
            "swap_to_heterogeneous_violation_worst": max(
                c["swap_to_heterogeneous"]["test_violation_rate"] for c in comparison["per_alpha"]
            ),
        },
    }
