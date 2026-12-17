"""Build the unified 6-case benchmark tree under ``benchmarks/cases/``.

Every case has the identical layout, so all drivers (ours and the baselines)
can treat them uniformly::

    benchmarks/cases/<case>/
        circuit.txt      descriptor: device rows + measure + objective + std
        sp_data/         netlist + BSIM4 models + params.sp (self-contained)

The descriptor keeps ``# spice_dir: sp_data`` (resolved **relative to the
descriptor itself**), so the tree is portable: copy it anywhere and it still
works, no absolute paths.

Run:  python benchmarks/build_cases.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # tcad/
CASES_DIR = ROOT / "benchmarks/cases"
LEGACY = ROOT / "legacy/hoist/openyield_dataset"
DIVERSE = ROOT / "benchmarks/_source_new_circuits"

# ngspice writes these next to the netlist while a case is being simulated; they
# are never inputs, so they must not leak into the published tree.
RUNTIME_ARTIFACTS = shutil.ignore_patterns(
    ".*",                      # .spice_eval.lock, .*-ngspice_threads_*.sp
    "*.ngspice_threads_*",
    "bsim4.out",
    "*.raw",
    "*.log",
    "__pycache__",
)

# case_id -> (source descriptor, source sp_data dir, extra manifest fields)
CASES = {
    # ---- 3 original high-dimensional SRAMs (memory domain) -------------------
    "sram18": dict(
        src_txt=LEGACY / "sram_freepdk45_reduced/circuit/sram_6t_cell_read_error.txt",
        src_sp=LEGACY / "sram_freepdk45_reduced/sp_data/sram_6t_cell_read_error",
        family="memory",
        threshold=0.173115,
        direction="gt",
        max_modes=2,
        train_spice=1024,
        chunk=250,
        mc=dict(n=5_000_000, pf=5.76e-5, se=3.394e-6, source="this work (5M real SPICE MC)"),
        note="6T SRAM cell read-disturb, 18D (6 MOS x vth0/u0/voff)",
    ),
    "sram243": dict(
        src_txt=LEGACY / "sram_freepdk45_reduced/circuit/sram_6t_medium_read_error.txt",
        src_sp=LEGACY / "sram_freepdk45_reduced/sp_data/sram_6t_medium_read_error",
        family="memory",
        threshold=1.085224e-05,
        direction="gt",
        max_modes=2,
        train_spice=1024,
        chunk=32,
        mc=dict(n=5_000_000, pf=5.95e-5, se=3.450e-6, source="this work (5M real SPICE MC)"),
        note="medium 6T SRAM array read-disturb, 243D (81 MOS)",
    ),
    "sram1203": dict(
        src_txt=LEGACY / "sram_freepdk45_small/circuit/sram_6t_1x1_read_error.txt",
        src_sp=LEGACY / "sram_freepdk45_small/sp_data/sram_6t_1x1_read_error",
        family="memory",
        threshold=1.171e-4,
        direction="gt",
        max_modes=2,
        train_spice=2048,
        chunk=8,
        mc=dict(n=5_000_000, pf=5.27e-5, se=3.246e-6, source="this work (5M real SPICE MC)"),
        note="1x1 6T SRAM read-disturb, 1203D (401 MOS)",
    ),
    # ---- 3 new open-source FreePDK45 circuits -------------------------------
    "ota5_joint3m": dict(
        src_txt=DIVERSE / "circuit/ota5_joint3m.txt",
        src_sp=DIVERSE / "sp_data/ota5_joint3m",
        family="analog",
        threshold=1.0,
        direction="gt",
        max_modes=6,
        train_spice=1024,
        chunk=250,
        mc=dict(n=2_000_000, pf=1.640e-4, se=0.0905e-4, source="this work (2M real SPICE MC)"),
        note="5T-OTA joint AC-gain + quiescent power, 15D, 3 modes",
    ),
    "strongarm30": dict(
        src_txt=DIVERSE / "circuit/strongarm30.txt",
        src_sp=DIVERSE / "sp_data/strongarm30",
        family="mixed-signal",
        threshold=-0.93036,
        direction="lt",
        max_modes=4,
        train_spice=1024,
        chunk=100,
        mc=dict(n=400_000, pf=7.825e-4, se=0.442e-4, source="this work (400k real SPICE MC)"),
        note="StrongARM dynamic latch comparator, 30D, strongly nonlinear",
    ),
    "bgr24_band": dict(
        src_txt=DIVERSE / "circuit/bgr24_band.txt",
        src_sp=DIVERSE / "sp_data/bgr24_band",
        family="reference",
        threshold=350.0,
        direction="gt",
        max_modes=4,
        train_spice=1024,
        chunk=500,
        mc=dict(n=1_000_000, pf=2.950e-4, se=1.717e-5, source="this work (1M real SPICE MC)"),
        note="8-MOS CMOS voltage reference two-sided tolerance band, 24D, 2 opposing modes",
    ),
    "ring7_band": dict(
        src_txt=DIVERSE / "circuit/ring7_band.txt",
        src_sp=DIVERSE / "sp_data/ring7_band",
        family="analog/clock",
        threshold=28.75,
        direction="gt",
        max_modes=4,
        train_spice=1024,
        chunk=50,
        mc=dict(n=200_000, pf=1.900e-4, se=0.308e-4, source="this work (real SPICE MC)"),
        note="7-stage ring oscillator two-sided period band, 42D, 2 opposing modes",
    ),
}


def rewrite_descriptor(src: Path, dst: Path, case: str) -> None:
    """Copy the descriptor, normalise the header, point spice_dir at ./sp_data."""
    out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        key = line.split(":", 1)[0].strip()
        if key == "# name":
            out.append(f"# name: {case}")
        elif key == "# spice_dir":
            out.append("# spice_dir: sp_data")
        else:
            out.append(line)
    dst.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    # ``root`` is relative to the repository top level so the tree stays portable
    # (the absolute path would bake this machine's checkout into the manifest).
    manifest = {"schema": "tcad-benchmark-v1", "root": "benchmarks/cases", "cases": {}}

    for case, spec in CASES.items():
        case_dir = CASES_DIR / case
        sp_dst = case_dir / "sp_data"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        shutil.copytree(spec["src_sp"], sp_dst, ignore=RUNTIME_ARTIFACTS)
        rewrite_descriptor(spec["src_txt"], case_dir / "circuit.txt", case)

        # dimension from the descriptor itself (single source of truth)
        n_dev, params = 0, set()
        for line in (case_dir / "circuit.txt").read_text().splitlines():
            line = line.strip()
            if line.startswith("M") and ":" in line:
                n_dev += 1
                for tok in line.split(":", 1)[1].split():
                    params.add(tok.split("=")[0])
        dim = n_dev * len(params)

        manifest["cases"][case] = dict(
            family=spec["family"],
            dimension=dim,
            n_devices=n_dev,
            params=sorted(params),
            threshold=spec["threshold"],
            direction=spec["direction"],
            max_modes=spec["max_modes"],
            train_spice=spec["train_spice"],
            mc_chunk=spec["chunk"],
            circuit_dir=f"benchmarks/cases/{case}",
            descriptor=f"benchmarks/cases/{case}/circuit.txt",
            spice_dir=f"benchmarks/cases/{case}/sp_data",
            mc_reference=spec["mc"],
            note=spec["note"],
        )
        print(f"[case] {case:14s} d={dim:5d}  dev={n_dev:4d}  tau={spec['threshold']:.6g}  "
              f"{spec['direction']}  {spec['family']}", flush=True)

    (CASES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ok] wrote {CASES_DIR/'manifest.json'}")


if __name__ == "__main__":
    main()
