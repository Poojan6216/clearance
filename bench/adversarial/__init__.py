"""Phase 7: break the gate on purpose and publish what breaks.

Every strategy under ``strategies/`` is a CPU-only analysis over a real, scored, labelled run
(``bench/results/scored/<run_id>/`` from Phase 6): it certifies with the product's own path
(``bench.real.methods.b7_clearance``), deploys the certificate on calls chosen to violate one
assumption, and writes what it measured to ``bench/results/adversarial/<strategy>.json``.
``run_adversarial.py`` runs them; ``scripts/gen_threat_model.py`` renders ``docs/threat-model.md``
with the weakest link first, and RESULTS.md carries the table of attacks that work.
"""

from __future__ import annotations
