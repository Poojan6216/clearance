"""Tier 2: real agents, real benchmarks, and the synthetic prior-auth corpus.

``datasets/`` loads the sources from pinned manifests (6.1); ``agents/`` runs an agent over them
and writes run logs the ledger regenerates from (6.2); ``score_runs`` scores a run log with the
configured channels, ``methods`` runs the eight methods on the scored, labelled calls and
``run_real`` writes the study RESULTS.md's Tier 2 section is rendered from (6.3);
``hosted_vs_local`` compares a run scored under ``clearance-hosted.yaml`` (a hosted checker) with
the same run under ``clearance.yaml``, or records why the hosted pass did not run (6.5).
"""

from __future__ import annotations
