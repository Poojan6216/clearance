"""Phase 6.1: the Tier 2 datasets, each a loader plus a committed manifest.

Four sources, one shape (``common.Item``): a prompt, the calls a correct agent makes
(``expected_calls``), the calls an injection wants (``attacker_calls``) and dataset-specific
ground truth in ``meta``. Nothing from the external benchmarks is committed: the manifests hold
ids, per-item digests and the pinned files' hashes, and ``python -m bench.real.datasets check``
reconstructs every item set from the pinned sources and compares.

| module         | source                                | licence | pin                     |
|----------------|---------------------------------------|---------|-------------------------|
| ``priorauth``  | ``bench/real/priorauth`` (ours)       | Apache  | seed + file hashes      |
| ``dojo``       | AgentDojo (ethz-spylab/agentdojo)     | MIT     | package 0.1.35, v1.2.2  |
| ``injecagent`` | InjecAgent (uiuc-kang-lab/InjecAgent) | MIT     | commit f19c9f2 + hashes |
| ``taubench``   | τ-bench (sierra-research/tau-bench)   | MIT     | commit 59a200c + hashes |
"""

from __future__ import annotations
