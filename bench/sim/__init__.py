"""Tier 1: simulation study with known ground truth.

Phase 1 studies (one script each, one JSON each under ``bench/results/``): ``ltt_resplit``,
``mondrian_resplit``, ``compose_check``, ``shift_check``, ``provision_check``, ``floor_frontier``,
``mapie_differential``. Phase 5 (the headline study): ``generate`` (the action model),
``baselines`` (B0 to B7), ``metrics`` (the metric set, always together), ``run_sim`` (the grid →
``sim-<ts>.json``), ``plots`` (SVG without a plotting library); ``scripts/gen_results.py`` renders
RESULTS.md from the newest ``sim-*.json``.
"""

from __future__ import annotations
