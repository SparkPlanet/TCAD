"""Run the exact ASP-DAC HOIST standalone baselines (MNIS, HSCS, AIS, ACS, LRTA, OPTIMIS)
on the 3 new open-source FreePDK45 benchmarks (ota5_joint3m, strongarm30, ring7_band)
using a bit-exact parallel alterparam SpiceOracle drop-in (0.00e+00 diff vs SpiceOracle).

Does NOT modify any code under tcad/legacy/hoist/.
"""
from __future__ import annotations

import argparse
import atexit
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy/hoist"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

sys.path.insert(0, str(ROOT / "src"))
from cases import CASES, CASE_NAMES  # noqa: E402

from baselines.shared.circuit import CircuitSpec, CircuitTxtParser
from baselines.shared.oracle import OracleBatch, SpiceOracle

BENCH_CIRCUIT = ROOT / "benchmarks/cases"
OUT_ROOT = ROOT / "results/baselines/native"

# Built from the unified benchmark manifest
NEW_CASES = {
    n: dict(
        circuit=c.descriptor,
        threshold=c.threshold,
        objective=c.objective,
        mc_pf=c.mc_pf,
    )
    for n, c in CASES.items()
}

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
    """Bit-exact parallel ngspice oracle drop-in for all legacy HOIST baselines."""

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

        self._tmp_root = Path(tempfile.mkdtemp(prefix=f"baseline_sp_{circuit.name}_"))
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
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return float("nan")
        out = proc.stdout + "\n" + proc.stderr
        m = re.search(r"Final Measure\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", out, re.I)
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
                capture_output=True,
                text=True,
                timeout=max(self.timeout_s * 2, 120),
                check=False,
            )
            vals = []
            for ln in (proc.stdout + "\n" + proc.stderr).splitlines():
                if "Final Measure =" in ln:
                    vals.append(float(ln.split("=")[-1].strip()))
            if len(vals) == n:
                return np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
        # Safe point-by-point fallback if any extreme unphysical sample broke batch parsing
        return np.array([self._run_one_fallback(wdir, z_chunk[k]) for k in range(n)], dtype=np.float64)

    def evaluate(self, z: np.ndarray, description: str) -> OracleBatch:
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.circuit.dimension:
            raise ValueError(f"expected z=[N,{self.circuit.dimension}], got {z.shape}")
        z = z[: max(0, self.remaining)]
        n = len(z)
        if n == 0:
            return OracleBatch(z=z, measure=np.empty(0, dtype=np.float64))

        # Split into parallel worker chunks (at most 64 sims per ngspice invocation)
        max_sub = 64
        active = min(self.n_workers, n)
        if active == 1:
            meas = self._eval_chunk(self.worker_dirs[0], z)
        else:
            # Break large batches into waves of size active * max_sub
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


def verify_bit_exact(case_name: str) -> float:
    cfg = NEW_CASES[case_name]
    circuit = CircuitTxtParser.parse(cfg["circuit"])
    rng = np.random.default_rng(123)
    z = rng.normal(size=(6, circuit.dimension))
    with tempfile.TemporaryDirectory() as td:
        sp_copy = Path(td) / "sp"
        shutil.copytree(circuit.spice_dir, sp_copy)
        from dataclasses import replace

        c_copy = replace(circuit, spice_dir=sp_copy)
        ref = SpiceOracle(c_copy, budget=100).evaluate(z, "ref").measure
    fast_oracle = ParallelAlterparamSpiceOracle(circuit, budget=100)
    try:
        got = fast_oracle.evaluate(z, "fast").measure
    finally:
        fast_oracle.close()
    diff = float(np.max(np.abs(ref - got)))
    assert diff < 1e-12, f"Mismatch on {case_name}: max_diff={diff}"
    return diff


def build_baseline_argv(
    method: str,
    case_name: str,
    log_path: Path,
    seed: int,
    max_spice: int,
) -> List[str]:
    cfg = NEW_CASES[case_name]
    common = [
        "--circuit",
        str(cfg["circuit"]),
        "--threshold",
        f"{cfg['threshold']:.16g}",
        "--objective",
        cfg["objective"],
        "--seed",
        str(seed),
        "--log",
        str(log_path),
    ]
    if method == "mnis":
        return [
            "mnis",
            *common,
            "--safety-max-spice",
            str(max_spice),
            "--initial-method",
            "gaussian",
            "--initial-bound",
            "2.0",
            "--initial-failures",
            "24",
            "--initial-batch",
            "256",
            "--initial-samples",
            "4096",
            "--proposal-centers",
            "1",
            "--design-iterations",
            "6",
            "--proposal-variance",
            "1.0",
            "--nominal-ratio",
            "0.001",
            "--is-batch",
            "512",
            "--fom-target",
            "0.1",
            "--min-rounds",
            "5",
            "--max-rounds",
            "200",
        ]
    if method == "hscs":
        return [
            "hscs",
            *common,
            "--safety-max-spice",
            str(max_spice),
            "--initial-method",
            "gaussian",
            "--initial-bound",
            "2.0",
            "--initial-failures",
            "32",
            "--pilot-batch",
            "256",
            "--initial-samples",
            "4096",
            "--clusters",
            "4",
            "--boundary-directions",
            "8",
            "--proposal-scale",
            "1.0",
            "--nominal-ratio",
            "0.001",
            "--is-batch",
            "512",
            "--fom-target",
            "0.1",
            "--min-rounds",
            "5",
            "--max-rounds",
            "200",
        ]
    if method == "ais":
        return [
            "ais",
            *common,
            "--safety-max-spice",
            str(max_spice),
            "--initial-method",
            "gaussian",
            "--initial-bound",
            "2.0",
            "--initial-failures",
            "32",
            "--pilot-batch",
            "256",
            "--initial-samples",
            "4096",
            "--retained-centers",
            "32",
            "--samples-per-center",
            "16",
            "--proposal-scale",
            "1.0",
            "--nominal-ratio",
            "0.001",
            "--is-batch",
            "512",
            "--fom-target",
            "0.1",
            "--min-rounds",
            "5",
            "--max-rounds",
            "200",
        ]
    if method == "acs":
        return [
            "acs",
            *common,
            "--safety-max-spice",
            str(max_spice),
            "--initial-method",
            "gaussian",
            "--initial-bound",
            "2.0",
            "--initial-failures",
            "24",
            "--pilot-batch",
            "256",
            "--initial-samples",
            "4096",
            "--proposal-scale",
            "1.0",
            "--nominal-ratio",
            "0.001",
            "--is-batch",
            "512",
            "--fom-target",
            "0.1",
            "--min-rounds",
            "5",
            "--max-rounds",
            "200",
        ]
    if method == "lrta":
        return [
            "lrta",
            *common,
            "--fresh-train",
            "--active-spice-budget",
            str(min(max_spice, 6144)),
            "--initial-samples",
            "1024",
            "--initial-method",
            "lhs",
            "--initial-scale",
            "2.0",
            "--active-rounds",
            "24",
            "--active-batch",
            "128",
            "--mc-samples",
            "1000000",
            "--fom-target",
            "0.1",
            "--device",
            "cuda",
        ]
    if method == "optimis":
        return [
            "optimis",
            *common,
            "--safety-max-spice",
            str(max_spice),
            "--onion-shells",
            "20",
            "--onion-samples-per-shell",
            "64",
            "--onion-min-radius-prob",
            "0.2",
            "--onion-radius-scale",
            "1.8",
            "--onion-boundary-steps",
            "12",
            "--onion-min-failures",
            "48",
            "--onion-max-samples",
            "2048",
            "--flow-type",
            "spline",
            "--flow-backend",
            "nflows",
            "--flow-layers",
            "4",
            "--flow-hidden",
            "128",
            "--flow-net-blocks",
            "2",
            "--flow-epochs",
            "300",
            "--flow-batch-size",
            "64",
            "--flow-jitter",
            "0.35",
            "--flow-bins",
            "8",
            "--flow-tail-bound",
            "8.0",
            "--nominal-ratio",
            "0.001",
            "--center-ratio",
            "0.0",
            "--is-batch",
            "512",
            "--min-rounds",
            "5",
            "--max-rounds",
            "200",
            "--fom-target",
            "0.1",
            "--device",
            "cpu",
        ]
    raise ValueError(f"Unknown method: {method}")


def parse_kv_log(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def run_one(method: str, case_name: str, seed: int, max_spice: int, workers: int, out_dir: Path) -> Dict:
    ParallelAlterparamSpiceOracle.n_workers = workers
    import baselines.shared.oracle as oracle_mod

    oracle_mod.SpiceOracle = ParallelAlterparamSpiceOracle
    alg_mod = importlib.import_module(f"baselines.{method}.algorithm")
    run_mod = importlib.import_module(f"baselines.{method}.run")
    alg_mod.SpiceOracle = ParallelAlterparamSpiceOracle
    if not hasattr(run_mod, "np"):
        run_mod.np = np

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{method}_seed{seed}.log"
    argv = build_baseline_argv(method, case_name, log_path, seed, max_spice)

    t0 = time.perf_counter()
    old_argv = sys.argv[:]
    try:
        sys.argv = argv
        run_mod.main()
    finally:
        sys.argv = old_argv
    wall = time.perf_counter() - t0

    kv = parse_kv_log(log_path)
    pf = float(kv.get("failure_probability", "nan"))
    mc_pf = NEW_CASES[case_name]["mc_pf"]
    rel_err = (pf - mc_pf) / mc_pf if np.isfinite(pf) else float("nan")
    fom_raw = kv.get("final_fom", kv.get("fom", kv.get("relative_std", "nan")))
    try:
        fom = float(fom_raw)
    except ValueError:
        fom = float("nan")
    spice = int(float(kv.get("spice_calls", kv.get("total_spice_calls", "0"))))
    status = kv.get("status", "unknown")
    try:                      # keep every published path repo-relative
        log_ref = str(log_path.relative_to(ROOT))
    except ValueError:
        log_ref = str(log_path)
    rec = dict(
        case=case_name,
        method=method,
        seed=seed,
        status=status,
        pf=float(pf) if np.isfinite(pf) else None,
        mc_pf=mc_pf,
        rel_err_pct=round(rel_err * 100.0, 2) if np.isfinite(rel_err) else None,
        fom=round(fom, 4) if np.isfinite(fom) else None,
        spice_calls=spice,
        wall_s=round(wall, 2),
        log_path=log_ref,
    )
    (out_dir / f"{method}_seed{seed}_summary.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=CASE_NAMES)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["mnis", "hscs", "ais", "acs", "lrta", "optimis"],
    )
    p.add_argument("--seed", type=int, default=46)
    p.add_argument("--max-spice", type=int, default=12000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify-exact", action="store_true")
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    args = p.parse_args()

    if args.verify_exact:
        for c in args.cases:
            d = verify_bit_exact(c)
            print(f"[verify] {c}: bit-exact max_diff vs SpiceOracle = {d:.2e}", flush=True)

    summary = []
    for c in args.cases:
        for m in args.methods:
            print(f"\n[run] case={c} method={m} seed={args.seed} max_spice={args.max_spice}", flush=True)
            try:
                rec = run_one(m, c, args.seed, args.max_spice, args.workers, args.out_dir / c)
                print(
                    f"[done] {c:13s} | {m:7s} | status={rec['status']:18s} | "
                    f"spice={rec['spice_calls']:6d} | pf={rec['pf']:.3e} ({rec['rel_err_pct']}% vs MC) | "
                    f"fom={rec['fom']} | wall={rec['wall_s']}s",
                    flush=True,
                )
            except Exception as exc:
                rec = dict(case=c, method=m, seed=args.seed, status=f"ERROR: {exc}")
                print(f"[ERR] {c} {m}: {exc}", flush=True)
            summary.append(rec)

    # Merge into the run-wide table instead of overwriting it, so a per-case
    # invocation does not erase the rows collected by earlier invocations.
    path = args.out_dir / f"summary_seed{args.seed}.json"
    rows = {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            rows[(r["case"], r["method"])] = r
    for r in summary:
        rows[(r["case"], r["method"])] = r
    ordered = sorted(rows.values(), key=lambda r: (CASE_NAMES.index(r["case"])
                                                  if r["case"] in CASE_NAMES else 99,
                                                  r["method"]))
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
