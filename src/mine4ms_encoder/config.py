"""Configuration loading with dotted overrides (e.g. stage_b.lora_rank=4)."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict with attribute access for nested sections."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def _schema(user_cfg: dict) -> dict:
    """Known settings: the user's config merged over the package's default config."""
    default = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    base = {}
    if default.exists():
        with open(default, encoding="utf-8") as fh:
            base = yaml.safe_load(fh) or {}

    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(base, user_cfg)


def _flat(d: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in d.items():
        out.append(prefix + k)
        if isinstance(v, dict):
            out += _flat(v, prefix + k + ".")
    return out


def _known(schema: dict, key: str) -> bool:
    node = schema
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg = copy.deepcopy(cfg)
    schema = _schema(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        if not _known(schema, key):
            import difflib
            near = difflib.get_close_matches(key, sorted(_flat(schema)), n=3)
            raise SystemExit(f"--set {key}: no such setting in the config" +
                             (f" (did you mean {', '.join(near)}?)" if near else "") +
                             ". A misspelled key would otherwise be ignored silently.")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    return Config(cfg)


def set_seed(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
