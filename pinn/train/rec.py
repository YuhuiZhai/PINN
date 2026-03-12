import os
import csv
import json
import math
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import torch
import matplotlib.pyplot as plt


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _to_scalar(x: Any) -> Any:
    """
    Convert common numeric-like objects to a python scalar for logging.
    - torch scalar tensor -> float
    - bool -> int (optional; here we keep bool as int)
    - int/float -> float
    - anything else -> returned as-is (will be stored but not plottable)
    """
    if torch.is_tensor(x):
        if x.numel() == 1:
            return float(x.detach().cpu().item())
        # For non-scalar tensors, store a summary; adjust if you prefer error instead.
        return float(x.detach().cpu().mean().item())
    if isinstance(x, bool):
        return int(x)
    if _is_number(x):
        return float(x)
    return x


def _flatten_dict(d: Dict[str, Any], prefix: str = "", sep: str = "/") -> Dict[str, Any]:
    """
    Flatten nested dictionaries:
      {"loss": {"eik": 1, "con": 2}} -> {"loss/eik": 1, "loss/con": 2}
    Non-dict values are kept as leaves.
    """
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key, sep=sep))
        else:
            out[key] = v
    return out


def namespace(prefix: str, d: Dict[str, Any], sep: str = "/") -> Dict[str, Any]:
    """Convenience helper: namespace('loss', {'eik': L_eik}) -> {'loss/eik': L_eik}"""
    return {f"{prefix}{sep}{k}": v for k, v in d.items()}


class MetricRecorder:
    def __init__(
        self,
        *,
        out_dir: str = "./plot",
        sep: str = "/",
        step_key: str = "step",
        keep_history: bool = True,
    ):
        self.out_dir = out_dir
        self.sep = sep
        self.step_key = step_key
        self.keep_history = keep_history

        os.makedirs(self.out_dir, exist_ok=True)

        self.steps: list[int] = []
        self.data: Dict[str, list[Any]] = {}  

    def update(self, step: int, metrics: Dict[str, Any]) -> None:
        flat = _flatten_dict(metrics, sep=self.sep)

        # Convert values to python scalars where possible
        flat = {k: _to_scalar(v) for k, v in flat.items()}

        # Append step
        self.steps.append(int(step))
        t = len(self.steps)  # new length

        # 1) For existing keys not provided this step, pad with NaN
        provided = set(flat.keys())
        for k, series in self.data.items():
            if k not in provided:
                series.append(float("nan"))

        # 2) For provided keys:
        #    - if new key, backfill with NaN for previous steps (t-1), then append value
        #    - else append value
        for k, v in flat.items():
            if k not in self.data:
                self.data[k] = [float("nan")] * (t - 1)
            self.data[k].append(v)

        # 3) Ensure all series have correct length (defensive)
        for k, series in self.data.items():
            if len(series) < t:
                series.extend([float("nan")] * (t - len(series)))

    def latest(self) -> Dict[str, Any]:
        """Return the most recent logged values (flat)."""
        if not self.steps:
            return {}
        i = len(self.steps) - 1
        out = {}
        for k, series in self.data.items():
            out[k] = series[i] if i < len(series) else float("nan")
        return out
    
    def plot(
        self,
        keys: Optional[Iterable[str]] = None,
        *,
        prefix: str = "metrics",
        logy: bool = True,
        dpi: int = 200,
        group_by: Optional[int] = None,
    ) -> Dict[str, str]:
        """
        Plot numeric curves.

        - keys: list of flattened keys to plot; if None, plots all numeric keys.
        - group_by:
            None -> single plot with all selected keys
            int  -> group by the first N path components (split by sep), and create one plot per group
                    Example: group_by=1 groups by 'loss', 'w', 'contrib', etc.
        Returns dict: group_name -> saved_png_path
        """
        if not self.steps:
            return {}

        x = self.steps

        # Determine plottable keys (numeric series)
        def is_plottable_series(series: list[Any]) -> bool:
            for v in series:
                if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    return True
            return False

        all_keys = sorted(self.data.keys())
        if keys is None:
            keys_sel = [k for k in all_keys if is_plottable_series(self.data[k])]
        else:
            keys_sel = [k for k in keys if k in self.data and is_plottable_series(self.data[k])]

        if not keys_sel:
            return {}

        def group_name(k: str) -> str:
            if group_by is None:
                return "all"
            parts = k.split(self.sep)
            return self.sep.join(parts[:group_by]) if parts else "all"

        groups: Dict[str, list[str]] = {}
        for k in keys_sel:
            g = group_name(k)
            groups.setdefault(g, []).append(k)

        out_paths: Dict[str, str] = {}

        for g, gkeys in groups.items():
            fig = plt.figure()
            for k in gkeys:
                y = self.data[k]
                plt.plot(x, y, label=k)
            plt.xlabel(self.step_key)
            plt.ylabel("value")
            if logy:
                plt.yscale("log")
            plt.legend()

            name = f"{prefix}_{g.replace(self.sep, '_')}.png"
            path = os.path.join(self.out_dir, name)
            fig.tight_layout()
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            out_paths[g] = path

        return out_paths
