"""A valid ``clearance.yaml`` for tests that need a whole configuration."""

from __future__ import annotations

from clearance.config import ClearanceConfig, load_config_text

BASE_CONFIG_TEXT = """\
version: 1
delta: 0.05
risk: selective
min_useful_automation: 0.10
roles:
  target:     { alpha: 0.010 }
  credential: { alpha: 0.005 }
  command:    { alpha: 0.005 }
  selector:   { alpha: 0.020 }
  control:    { alpha: 0.020 }
  content:    { alpha: 0.050 }
role_assignment:
  by_name:
    - { pattern: "(to|recipient)$", role: target }
    - { pattern: "(token|api_key)$", role: credential }
  default: content
channels:
  target:     [schema, grounding, agreement]
  credential: [schema, allowlist, agreement]
  command:    [schema, grounding, agreement]
  selector:   [schema, grounding]
  control:    [allowlist]
  content:    [grounding]
  combine: min
inference:
  checker:   { provider: mlx, model: "mlx-community/Qwen3-8B-4bit" }
  resident: 1
certificate:
  horizon_calls: 5000
  shift_monitor: { enabled: true, window: 200 }
hold:
  mode: exit_code
"""


def base_config(**overrides: str) -> ClearanceConfig:
    """The base configuration, with whole lines replaced by ``{needle: replacement_line}``."""
    text = BASE_CONFIG_TEXT
    for needle, replacement in overrides.items():
        lines = text.splitlines()
        idx = next(i for i, line in enumerate(lines) if needle in line)
        lines[idx] = replacement
        text = "\n".join(lines) + "\n"
    return load_config_text(text, source="<base_config>")
