"""Single access point for the unified benchmark tree (``benchmarks/cases/``).

All drivers (ours and the baselines) go through this module, so there is exactly
one place that knows where a case lives and what its threshold/direction is.

    from cases import CASES, get
    entry = get("ring7_band")
    entry.descriptor      # .../benchmarks/cases/ring7_band/circuit.txt
    entry.spice_dir       # .../benchmarks/cases/ring7_band/sp_data
    entry.threshold       # 28.75
    entry.direction       # "gt" | "lt"
    entry.objective       # "max" | "min"   (converted from direction)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

TCAD = Path(__file__).resolve().parents[1]
CASES_ROOT = TCAD / "benchmarks/cases"
MANIFEST_PATH = CASES_ROOT / "manifest.json"


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    dimension: int
    n_devices: int
    threshold: float
    direction: str          # "gt" (fail if measure > tau) or "lt"
    max_modes: int
    train_spice: int
    mc_chunk: int
    descriptor: Path
    spice_dir: Path
    mc_pf: float
    mc_n: int
    note: str

    @property
    def objective(self) -> str:
        """Objective as understood by the legacy HOIST baselines."""
        return "max" if self.direction == "gt" else "min"

    @property
    def active_sp(self) -> str:
        for line in self.descriptor.read_text(encoding="utf-8").splitlines():
            if line.startswith("# active_sp:"):
                return line.split(":", 1)[1].strip()
        raise ValueError(f"missing '# active_sp:' in {self.descriptor}")


def load_manifest() -> Dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _to_case(name: str, e: Dict) -> Case:
    return Case(
        name=name,
        family=e["family"],
        dimension=int(e["dimension"]),
        n_devices=int(e["n_devices"]),
        threshold=float(e["threshold"]),
        direction=str(e["direction"]),
        max_modes=int(e["max_modes"]),
        train_spice=int(e["train_spice"]),
        mc_chunk=int(e.get("mc_chunk", 64)),
        descriptor=(TCAD / e["descriptor"]).resolve(),
        spice_dir=(TCAD / e["spice_dir"]).resolve(),
        mc_pf=float(e["mc_reference"]["pf"]),
        mc_n=int(e["mc_reference"]["n"]),
        note=e.get("note", ""),
    )


CASES: Dict[str, Case] = {
    name: _to_case(name, entry)
    for name, entry in load_manifest()["cases"].items()
}
CASE_NAMES: List[str] = list(CASES)


def get(name: str) -> Case:
    if name not in CASES:
        raise KeyError(f"unknown case '{name}'; available: {CASE_NAMES}")
    return CASES[name]
