# projects/lynceus-notebooks/src/lynceus_notebooks/metrics/__init__.py


import json
import re
from pathlib import Path

import polars as pl

from lynceus_notebooks.metrics.common import BEDROC_PREFIX, fraction_label


def load_results(json_dir: str | Path) -> pl.DataFrame:
    root = Path(json_dir).expanduser().resolve()
    paths = sorted(root.rglob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No .json files found under {root}")

    rows = []
    for idx, path in enumerate(paths):
        data = json.loads(path.read_text())
        if "metrics" not in data:
            continue
        match = re.search(r"(\d+)", path.stem)
        row = {
            "run": data["model_type"],
            "round": int(match.group(1)) if match else idx,
        }
        for m in data["metrics"]:
            frac = fraction_label(m["Top %"] / 100)
            row[f"recall@{frac}"] = m["Recall"]
            row[f"ef@{frac}"] = m["EF"]
            for k, v in m.items():
                if k.lower().startswith("bedroc"):
                    suffix = k[len("bedroc") :].strip()
                    row[f"{BEDROC_PREFIX} {suffix}".strip()] = v
        rows.append(row)
    return pl.DataFrame(rows)


def load_curves(json_dir: str | Path) -> pl.DataFrame:
    root = Path(json_dir).expanduser().resolve()
    paths = sorted(root.rglob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No .json files found under {root}")

    rows = []
    for idx, path in enumerate(paths):
        data = json.loads(path.read_text())
        if "metrics" not in data:
            continue
        match = re.search(r"(\d+)", path.stem)
        run_name = data["model_type"]
        round_idx = int(match.group(1)) if match else idx
        for m in data["metrics"]:
            rows.append(
                {
                    "run": run_name,
                    "round": round_idx,
                    "fraction": m["Top %"] / 100,
                    "recall": m["Recall"],
                }
            )
    return pl.DataFrame(rows)
