"""Mean and standard deviation over seeds, and JSON output."""

import json
from pathlib import Path

import numpy as np


def over_seeds(runs):
    """Mean and population standard deviation of a list of metric dictionaries."""
    return {key: {"mean": float(np.mean([r[key] for r in runs])), "std": float(np.std([r[key] for r in runs]))}
            for key in runs[0]}


def describe(name, val, test):
    return (f"{name:24s} val score {val['score']['mean']:.4f} | test R@1 {test['R@1']['mean']:.4f} "
            f"R@10 {test['R@10']['mean']:.4f} ± {test['R@10']['std']:.4f} medR {test['medR']['mean']:.0f}")


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
