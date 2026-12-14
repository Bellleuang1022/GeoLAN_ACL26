# code/GeoLAN/train_from_yaml.py
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def _set_in_dict(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def _parse_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> List[Tuple[str, Any]]:
    """
    Flatten nested dicts into dotted keys for argparse flags.
    Example: {"a": {"b": 1}} -> [("a.b", 1)]
    """
    out: List[Tuple[str, Any]] = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.extend(_flatten_dict(v, prefix=key))
        else:
            out.append((key, v))
    return out


def _dict_to_argv(cfg: Dict[str, Any]) -> List[str]:
    argv: List[str] = []
    for k, v in _flatten_dict(cfg):
        flag = f"--{k}"
        if isinstance(v, bool):
            if v:
                argv.append(flag)
        elif v is None:
            continue
        elif isinstance(v, (list, tuple)):
            argv.extend([flag, ",".join(str(x) for x in v)])
        else:
            argv.extend([flag, str(v)])
    return argv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override YAML keys: --set key=value (repeatable).",
    )
    a = p.parse_args()

    cfg_path = Path(a.config).expanduser().resolve()
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    for item in a.set:
        if "=" not in item:
            raise ValueError(f"Bad --set '{item}'. Expected key=value")
        k, raw = item.split("=", 1)
        _set_in_dict(cfg, k.strip(), _parse_value(raw.strip()))

    this_dir = Path(__file__).resolve().parent
    code_dir = this_dir.parent  # .../code

    # Ensure we can import the trainer module that lives alongside this file
    # (e.g., .../GeoLAN/src/trainer.py) as well as any top-level helpers.
    sys.path.insert(0, str(this_dir))
    sys.path.insert(0, str(code_dir))

    trainer_argv = ["trainer.py"] + _dict_to_argv(cfg)

    import trainer  # noqa: E402

    sys.argv = trainer_argv
    trainer.main()


if __name__ == "__main__":
    main()
