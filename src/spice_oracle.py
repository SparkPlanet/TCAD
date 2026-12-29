"""Standalone bit-exact parallel ngspice oracle using batched ``alterparam``.

Shared by DORAX experiment drivers (progressive classical-LS comparison,
dimensional scaling probe, and golden Monte Carlo) with zero dependency on
external baseline implementations.
"""
from __future__ import annotations

import atexit
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy/hoist"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

from baselines.shared.circuit import CircuitSpec  # noqa: E402
from baselines.shared.oracle import OracleBatch  # noqa: E402


def _parse_deck_parts(sp_path: Path) -> Tuple[str, List[str]]:
    text = sp_path.read_text(encoding="utf-8")
    idx_ctrl = text.index(".control")
    idx_endc = text.index(".endc")
    header = text[:idx_ctrl]
    ctrl_body = text[idx_ctrl + len(".control") : idx_endc]
    inner_cmds = [
        ln.strip()
        for ln in ctrl_body.splitlines()
        if ln.strip() and ln.strip() != "quit" and not ln.strip().startswith("set numdgt")
    ]
    return header, inner_cmds


class ParallelAlterparamSpiceOracle:
    """Bit-exact parallel ngspice oracle with isolated per-worker netlist copies."""

    n_workers: int = 8

    def __init__(self, circuit: CircuitSpec, budget: int, timeout_s: int = 60):
        if budget <= 0:
            raise ValueError("budget must be positive")
        self.circuit = circuit
        self.budget = int(budget)
        self.timeout_s = int(timeout_s)
        self.calls = 0
        self.failed_calls = 0

        self.header, self.inner_cmds = _parse_deck_parts(circuit.spice_dir / circuit.active_sp)
        self.param_meta: List[Tuple[str, float, float]] = []
        for mos in circuit.mos_list:
            for pname, nom, rstd in zip(mos.params, mos.nominal, mos.std):
                self.param_meta.append((f"M{mos.mos_id}_{pname}", float(nom), abs(float(nom * rstd))))

        self._tmp_root = Path(tempfile.mkdtemp(prefix=f"dorax_sp_{circuit.name}_"))
        self.worker_dirs: List[Path] = []
        for i in range(self.n_workers):
            wdir = self._tmp_root / f"w{i}"
            shutil.copytree(circuit.spice_dir, wdir)
            self.worker_dirs.append(wdir)
        self._pool = ThreadPoolExecutor(max_workers=self.n_workers)
        atexit.register(self.close)

    def close(self) -> None:
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass
        shutil.rmtree(self._tmp_root, ignore_errors=True)

    @property
    def remaining(self) -> int:
        return self.budget - self.calls

    def _run_one_fallback(self, wdir: Path, z_row: np.ndarray) -> float:
        lines = ["* Fallback single sample\n"]
        for (key, nom, scale), zv in zip(self.param_meta, z_row):
            lines.append(f".param {key} = {nom + scale * float(zv):.12e}\n")
        (wdir / "params.sp").write_text("".join(lines), encoding="utf-8")
        try:
            proc = subprocess.run(
                ["ngspice", "-b", self.circuit.active_sp],
                cwd=wdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return float("nan")
        out = proc.stdout + "\n" + proc.stderr
        m = re.search(r"Final Measure\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", out, re.I)
        if m is None and self.circuit.measure_name:
            m = re.search(
                rf"(?<![\w]){re.escape(self.circuit.measure_name)}\s*=\s*"
                r"([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)",
                out,
                re.I,
            )
        return float(m.group(1)) if m else float("nan")

    def _eval_chunk(self, wdir: Path, z_chunk: np.ndarray) -> np.ndarray:
        n = len(z_chunk)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if n == 1:
            return np.array([self._run_one_fallback(wdir, z_chunk[0])], dtype=np.float64)

        lines = [".control", "    set numdgt=15"]
        for k in range(n):
            zk = z_chunk[k]
            for j, (key, nom, scale) in enumerate(self.param_meta):
                lines.append(f"    alterparam {key}={nom + scale * float(zk[j]):.12e}")
            lines.append("    reset")
            for cmd in self.inner_cmds:
                lines.append(f"    {cmd}")
            lines.append("    destroy all")
        lines.extend(["    quit", ".endc", ".end"])
        (wdir / "batch.sp").write_text(self.header + "\n".join(lines) + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                ["ngspice", "-b", "batch.sp"],
                cwd=wdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=max(self.timeout_s * 2, 120),
                check=False,
            )
            out = proc.stdout + "\n" + proc.stderr
            vals = [
                float(m.group(1))
                for m in re.finditer(r"Final Measure\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", out, re.I)
            ]
            if len(vals) != n and self.circuit.measure_name:
                vals = [
                    float(m.group(1))
                    for m in re.finditer(
                        rf"(?<![\w]){re.escape(self.circuit.measure_name)}\s*=\s*"
                        r"([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)",
                        out,
                        re.I,
                    )
                ]
            if len(vals) == n:
                return np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
        return np.array([self._run_one_fallback(wdir, z_chunk[k]) for k in range(n)], dtype=np.float64)

    def evaluate(self, z: np.ndarray, description: str = "") -> OracleBatch:
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.circuit.dimension:
            raise ValueError(f"expected z=[N,{self.circuit.dimension}], got {z.shape}")
        z = z[: max(0, self.remaining)]
        n = len(z)
        if n == 0:
            return OracleBatch(z=z, measure=np.empty(0, dtype=np.float64))

        max_sub = 64
        active = min(self.n_workers, n)
        if active == 1:
            meas = self._eval_chunk(self.worker_dirs[0], z)
        else:
            parts_all = []
            step = active * max_sub
            for s in range(0, n, step):
                sub = z[s : s + step]
                chunks = [c for c in np.array_split(sub, min(active, len(sub))) if len(c) > 0]
                futs = [
                    self._pool.submit(self._eval_chunk, self.worker_dirs[i], chunks[i])
                    for i in range(len(chunks))
                ]
                parts_all.extend(f.result() for f in futs)
            meas = np.concatenate(parts_all, axis=0)

        self.calls += n
        self.failed_calls += int(np.sum(~np.isfinite(meas)))
        return OracleBatch(z=z, measure=meas)
