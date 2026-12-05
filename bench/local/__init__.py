"""Measurements of the local checkers on the reference machine (BUILD_SPEC Phase 3.5).

``checker_smoke.py`` loads each pinned checker from the Hugging Face cache, times the load, runs
the agreement prompt over the first calls of the synthetic prior-auth corpus and records latency,
peak memory and macOS memory pressure while the model is resident. Its output,
``bench/results/local-inference.json``, is one of the two files ``scripts/gen_local_inference.py``
renders ``docs/local-inference.md`` from.
"""
