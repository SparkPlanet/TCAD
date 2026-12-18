"""Bit-exact high-throughput parallel SPICE Monte Carlo golden reference runner.

Uses verified 0.00e+00 bit-exact ngspice `alterparam` + `reset` batch loops across
10 parallel CPU workers, checkpointing progress and saving every failing sample
(fail_x, fail_y) for exact per-mode golden verification.
"""
from __future__ import annotations

import argparse
import json
import math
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
sys.path.insert(0, str(ROOT / "src"))
from cases import CASES, CASE_NAMES  # noqa: E402

OUT_BASE = ROOT / "results/mc_golden"

def _parse_measure_name(descriptor: Path) -> str:
    for ln in descriptor.read_text(encoding="utf-8").splitlines():
        if ln.startswith("# measure:"):
            return ln.split(":", 1)[1].strip()
    return "Final Measure"


# Built from the unified benchmark manifest (benchmarks/cases/manifest.json)
CIRCUIT_CFG = {
    n: dict(
        n_mos=c.n_devices,
        threshold=c.threshold,
        direction=c.direction,
        chunk_per_proc=c.mc_chunk,
        default_n=c.mc_n,
        sp_dir=c.spice_dir,
        sp_file=c.active_sp,
        measure_name=_parse_measure_name(c.descriptor),
    )
    for n, c in CASES.items()
}


def _parse_circuit_parts(sp_path: Path) -> Tuple[str, List[str]]:
    sp_orig = sp_path.read_text()
    idx_ctrl = sp_orig.index(".control")
    idx_endc = sp_orig.index(".endc")
    header = sp_orig[:idx_ctrl]
    ctrl_body = sp_orig[idx_ctrl + len(".control") : idx_endc]
    inner_cmds = [
        ln.strip()
        for ln in ctrl_body.splitlines()
        if ln.strip() and ln.strip() != "quit" and not ln.strip().startswith("set numdgt")
    ]
    return header, inner_cmds


def _eval_batch_in_worker(
    worker_dir: Path,
    header: str,
    inner_cmds: List[str],
    n_mos: int,
    Z: np.ndarray,
    std: float = 0.05,
    measure_name: str = "Final Measure",
) -> np.ndarray:
    n = len(Z)
    lines = [".control", "    set numdgt=15"]
    for k in range(n):
        zk = Z[k]
        for i in range(n_mos):
            lines.append(f"    alterparam M{i}_vth0={1.0 + std * zk[3 * i]:.10f}")
            lines.append(f"    alterparam M{i}_u0={1.0 + std * zk[3 * i + 1]:.10f}")
            lines.append(f"    alterparam M{i}_voff={1.0 + std * zk[3 * i + 2]:.10f}")
        lines.append("    reset")
        for cmd in inner_cmds:
            lines.append(f"    {cmd}")
        lines.append("    destroy all")
    lines.extend(["    quit", ".endc", ".end"])
    batch_sp = worker_dir / "batch.sp"
    batch_sp.write_text(header + "\n".join(lines) + "\n")

    res = subprocess.run(
        ["ngspice", "-b", "batch.sp"],
        cwd=worker_dir,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    pat = re.compile(rf"{re.escape(measure_name)}\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)")
    vals = []
    for ln in (res.stdout + "\n" + res.stderr).splitlines():
        if measure_name in ln and "=" in ln:
            m = pat.search(ln)
            if m:
                vals.append(float(m.group(1)))
    if len(vals) != n:
        raise RuntimeError(
            f"ngspice parsed {len(vals)}/{n} measures ('{measure_name}') in {worker_dir}\n"
            f"tail stderr: {res.stderr[-400:]}"
        )
    return np.asarray(vals, dtype=np.float64)


def run_mc(case_name: str, n_total: int, workers: int = 10, seed: int = 202601,
           out_base: Path | None = None, chunk_override: int | None = None) -> Dict:
    cfg = CIRCUIT_CFG[case_name]
    n_mos = int(cfg["n_mos"])
    dim = 3 * n_mos
    tau = float(cfg["threshold"])
    direction = str(cfg["direction"])
    measure_name = str(cfg["measure_name"])
    chunk_per_proc = int(chunk_override or cfg["chunk_per_proc"])
    round_size = workers * chunk_per_proc

    out_dir = (out_base or OUT_BASE) / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_src = Path(cfg["sp_dir"])
    header, inner_cmds = _parse_circuit_parts(sp_src / cfg["sp_file"])

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    done = 0
    n_hits = 0
    fail_x_list: List[np.ndarray] = []
    fail_y_list: List[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix=f"mc_{case_name}_") as td:
        td_p = Path(td)
        worker_dirs = []
        p0 = "\n".join(f".param M{i}_vth0=1.0 M{i}_u0=1.0 M{i}_voff=1.0" for i in range(n_mos)) + "\n"
        for w in range(workers):
            wd = td_p / f"w{w}"
            shutil.copytree(sp_src, wd)
            (wd / "params.sp").write_text(p0)
            worker_dirs.append(wd)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            while done < n_total:
                cur_n = min(round_size, n_total - done)
                Z_round = rng.normal(size=(cur_n, dim))
                chunks = np.array_split(Z_round, min(workers, cur_n))
                futs = [
                    ex.submit(_eval_batch_in_worker, worker_dirs[w], header, inner_cmds, n_mos, ch, 0.05, measure_name)
                    for w, ch in enumerate(chunks)
                    if len(ch) > 0
                ]
                y_round = np.concatenate([f.result() for f in futs], axis=0)
                if direction == "gt":
                    hit = y_round > tau
                else:
                    hit = y_round < tau

                done += cur_n
                cur_hits = int(np.sum(hit))
                if cur_hits > 0:
                    n_hits += cur_hits
                    fail_x_list.append(Z_round[hit])
                    fail_y_list.append(y_round[hit])

                dt = time.perf_counter() - t_start
                pf = n_hits / float(done)
                se = math.sqrt(pf * (1.0 - pf) / float(done)) if n_hits > 0 else 0.0
                fom = se / pf if n_hits > 0 else float("inf")
                rate = done / max(dt, 1e-6)
                eta_s = (n_total - done) / max(rate, 1e-6)

                if done == n_total or (done // round_size) % max(1, (n_total // round_size) // 20) == 0:
                    print(
                        f"[MC][{case_name}] N={done:7d}/{n_total} hits={n_hits:4d} "
                        f"pf={pf:.4e} se={se:.2e} fom={fom:.4f} | {rate:.1f} sims/s "
                        f"elapsed={dt/60:.1f}m eta={eta_s/60:.1f}m",
                        flush=True,
                    )
                    summary = dict(
                        case=case_name,
                        dim=dim,
                        threshold=tau,
                        direction=direction,
                        seed=seed,
                        n_samples=done,
                        n_target=n_total,
                        n_hits=n_hits,
                        pf=pf,
                        se=se,
                        fom=round(fom, 4) if math.isfinite(fom) else 999.0,
                        wall_s=round(dt, 2),
                        sims_per_s=round(rate, 2),
                        status="done" if done >= n_total else "running",
                    )
                    (out_dir / "mc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    if fail_x_list:
                        np.savez(
                            out_dir / "mc_failures.npz",
                            fail_x=np.concatenate(fail_x_list, axis=0),
                            fail_y=np.concatenate(fail_y_list, axis=0),
                        )

    return json.loads((out_dir / "mc_summary.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CIRCUIT_CFG.keys()))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="override output root (for smoke tests; avoids clobbering golden refs)")
    args = ap.parse_args()
    n_tot = args.n if args.n is not None else int(CIRCUIT_CFG[args.case]["default_n"])
    res = run_mc(args.case, n_tot, workers=args.workers, seed=args.seed, out_base=args.out_dir, chunk_override=args.chunk)
    print(json.dumps(res, indent=2), flush=True)
