"""Pure-CPU end-to-end runtime benchmark across all six FreePDK45 circuits.

Forces CUDA_VISIBLE_DEVICES="" and PyTorch device="cpu" throughout:
  1. Stage 1 Surrogate Training (400 epochs on exact train.sdat, strictly on CPU)
  2. Stage 2-4 DORAX Sampling & Integration (bcdis.run_bcdis with device="cpu",
     8 parallel single-threaded ngspice-42 workers)
  3. Accurate wall-clock separation of:
       - Stage 1 Surrogate Train (CPU, s)
       - Stage 2-4 Alg. Overhead (CPU, s) = total_wall_s - total_spice_s
       - Stage 2-4 Physical SPICE Time (s)
       - Estimated Stage 1 DoE SPICE Time (s) from measured 8-worker per-call SPICE time
         (plus exact end-to-end CPU algorithmic share)

Saves results to: results/cpu_runtime_bench/cpu_runtime_summary.json
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "universe_src_gpu"))
sys.path.insert(0, str(ROOT / "legacy/hoist"))

import torch
torch.set_num_threads(min(8, os.cpu_count() or 8))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NGSPICE_NUM_THREADS"] = "1"
import bcdis  # noqa: E402
from cases import CASES  # noqa: E402
from v16_surrogate.model import TrainConfig, V16Trainer  # noqa: E402

SIX_CASES = ["sram18", "sram243", "sram1203", "ota5_joint3m", "strongarm30", "bgr24_band"]
OUT_DIR = ROOT / "results/cpu_runtime_bench"


def bench_case(case_name: str, seeds: list[int], workers: int, manifest_path: Path) -> dict:
    c = CASES[case_name]
    sdat_path = ROOT / "results/main" / case_name / "train.sdat"

    # 1. Measure Stage 1 Surrogate Training strictly on CPU
    # Allow PyTorch CPU multi-threading during training/inference? Keep default PyTorch threads on CPU
    # while ngspice workers stay OMP_NUM_THREADS=1.
    with tempfile.TemporaryDirectory(prefix=f"cpu_train_{case_name}_") as td:
        tmp_ckpt = Path(td) / "v16_cpu.pth"
        t0 = time.perf_counter()
        cfg = TrainConfig(epochs=400, batch_size=128, seed=42, device="cpu", objective=c.objective)
        V16Trainer(cfg).train(sdat_path, tmp_ckpt)
        train_cpu_s = time.perf_counter() - t0
    print(f"  [CPU train] {case_name:14s}: {train_cpu_s:7.2f}s (epochs=400, N_train={c.train_spice})", flush=True)

    # 2. Measure Stage 2-4 DORAX strictly on CPU + real 8-worker ngspice
    runs = []
    for seed in seeds:
        run_dir = OUT_DIR / case_name / f"cpu_seed{seed}"
        t_wall0 = time.perf_counter()
        res = bcdis.run_bcdis(
            case_name=case_name,
            out_dir=run_dir,
            seed=seed,
            max_batches=16,
            max_modes=c.max_modes,
            target_fom=0.1,
            workers=workers,
            device="cpu",
            threshold_override=c.threshold,
            direction=c.direction,
            manifest_path=manifest_path,
        )
        wall_s = time.perf_counter() - t_wall0
        tm = res.get("timing", {})
        spice_s = float(tm.get("total_spice_s", 0.0))
        inner_wall_s = float(tm.get("total_wall_s", wall_s))
        post_alg_cpu_s = max(inner_wall_s - spice_s, 0.0)
        new_calls = int(res.get("new_spice_calls", 0))
        per_call_s = spice_s / max(new_calls, 1)
        est_train_spice_s = per_call_s * c.train_spice
        tot_e2e_spice_s = est_train_spice_s + spice_s
        tot_e2e_cpu_alg_s = train_cpu_s + post_alg_cpu_s
        tot_e2e_wall_s = tot_e2e_spice_s + tot_e2e_cpu_alg_s

        rec = dict(
            seed=seed,
            status=res.get("status"),
            new_spice_calls=new_calls,
            total_spice_calls=int(res.get("total_spice_calls", 0)),
            pf=float(res.get("pf", 0.0)),
            fom=float(res.get("fom", 0.0)),
            train_cpu_s=round(train_cpu_s, 3),
            post_alg_cpu_s=round(post_alg_cpu_s, 3),
            post_spice_s=round(spice_s, 3),
            post_wall_s=round(inner_wall_s, 3),
            post_alg_share_pct=round(post_alg_cpu_s / max(inner_wall_s, 1e-9) * 100.0, 2),
            est_train_spice_s=round(est_train_spice_s, 2),
            e2e_cpu_alg_s=round(tot_e2e_cpu_alg_s, 2),
            e2e_spice_s=round(tot_e2e_spice_s, 2),
            e2e_wall_s=round(tot_e2e_wall_s, 2),
            e2e_alg_share_pct=round(tot_e2e_cpu_alg_s / max(tot_e2e_wall_s, 1e-9) * 100.0, 2),
            timing_raw=tm,
        )
        runs.append(rec)
        print(
            f"  [CPU run ] {case_name:14s} seed={seed}: post_alg={post_alg_cpu_s:6.2f}s "
            f"post_spice={spice_s:6.2f}s (post_share={rec['post_alg_share_pct']:5.1f}%) | "
            f"e2e_alg={tot_e2e_cpu_alg_s:6.2f}s e2e_spice={tot_e2e_spice_s:7.2f}s "
            f"(e2e_share={rec['e2e_alg_share_pct']:5.1f}%)",
            flush=True,
        )

    def _mean(k):
        return round(sum(r[k] for r in runs) / len(runs), 3)

    return dict(
        case=case_name,
        dim=c.dimension,
        train_spice=c.train_spice,
        n_seeds=len(runs),
        torch_threads=torch.get_num_threads(),
        cuda_available=torch.cuda.is_available(),
        train_cpu_s=round(train_cpu_s, 2),
        post_alg_cpu_s=_mean("post_alg_cpu_s"),
        post_spice_s=_mean("post_spice_s"),
        post_wall_s=_mean("post_wall_s"),
        post_alg_share_pct=round(_mean("post_alg_cpu_s") / max(_mean("post_wall_s"), 1e-9) * 100.0, 2),
        est_train_spice_s=_mean("est_train_spice_s"),
        e2e_cpu_alg_s=round(train_cpu_s + _mean("post_alg_cpu_s"), 2),
        e2e_spice_s=round(_mean("est_train_spice_s") + _mean("post_spice_s"), 2),
        e2e_wall_s=round(train_cpu_s + _mean("post_alg_cpu_s") + _mean("est_train_spice_s") + _mean("post_spice_s"), 2),
        e2e_alg_share_pct=round(
            (train_cpu_s + _mean("post_alg_cpu_s"))
            / max(train_cpu_s + _mean("post_alg_cpu_s") + _mean("est_train_spice_s") + _mean("post_spice_s"), 1e-9)
            * 100.0,
            2,
        ),
        runs=runs,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=SIX_CASES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[46])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "results/main_5seed/manifest.json"
    out_json = OUT_DIR / "cpu_runtime_summary.json"
    summary = json.loads(out_json.read_text()) if out_json.exists() else {}

    print(f"[info] CUDA available: {torch.cuda.is_available()} | torch CPU threads: {torch.get_num_threads()}", flush=True)
    for cname in args.cases:
        print(f"\n================ {cname} ================", flush=True)
        summary[cname] = bench_case(cname, args.seeds, args.workers, manifest_path)
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[ok] saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
