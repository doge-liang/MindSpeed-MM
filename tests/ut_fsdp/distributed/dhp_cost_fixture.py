"""Synthetic estimator fixture for deterministic four-rank routing regressions."""

import atexit
import json
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace


def cost_profile():
    return {"degrees": {
        str(cp): {
            "compute": [1 / cp, 0, 0], "communication": [0, 0],
            "attention_compute": [1 / cp, 0, 0], "attention_communication": [0, 0],
            "bandwidth_bytes_per_ms": None if cp == 1 else 1,
        } for cp in range(1, 5)
    }}


@cache
def _profile_path():
    with NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as profile:
        atexit.register(Path(profile.name).unlink, missing_ok=True)
        json.dump(cost_profile(), profile)
        return profile.name


def router_config(samples_per_step, tokens_per_rank=8, warmup_steps=1, **kwargs):
    return SimpleNamespace(samples_per_step=samples_per_step, tokens_per_rank=tokens_per_rank,
                           warmup_steps=warmup_steps, cost_profile_path=_profile_path(), **kwargs)
