<div align="center">

# surrogate-nl-transient-roms

**Numerical illustrations for the review<br>
*Surrogate-assisted reduced-order models for geometrically nonlinear structural transients***

[![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-1.26-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/scipy-1.15-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![fea_engine](https://img.shields.io/badge/fea__engine-25705ea-2E7D32?logo=github&logoColor=white)](https://github.com/abhi2k16/fea-rom-computation-suite/tree/25705ea/fea_engine)
[![rom_engine](https://img.shields.io/badge/rom__engine-25705ea-6A1B9A?logo=github&logoColor=white)](https://github.com/abhi2k16/fea-rom-computation-suite/tree/25705ea/rom_engine)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

*Does a reduced-order model that predicts a new load well also predict a new **modal mixture** well?*<br>
Two clamped–clamped beams, five model families, and a test protocol that varies the mixture on purpose.

</div>

<p align="center">
  <img src="docs/flat_beam.png" width="48%" alt="Flat clamped-clamped beam: 40-element mesh and modes 1, 3 and 5"/>
  &nbsp;
  <img src="docs/curved_beam.png" width="48%" alt="Shallow curved beam: 40-element mesh and symmetric modes S1, S2 and S3"/>
</p>
<p align="center"><sub><b>Left:</b> flat beam, modes 1, 3, 5 (79.0 / 426.7 / 1053.8 Hz). <b>Right:</b> shallow curved beam, h/t = 4, modes S1–S3 (302.8 / 469.8 / 1057.1 Hz).</sub></p>

---

## Contents

- [What is in here](#what-is-in-here)
- [Headline results](#headline-results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Workflow](#workflow)
- [Running the flat beam](#running-the-flat-beam)
- [Running the curved beam](#running-the-curved-beam)
- [Reproducing the manuscript figures](#reproducing-the-manuscript-figures)
- [Reproducibility and integrity checks](#reproducibility-and-integrity-checks)
- [Data](#data)
- [Citation](#citation) · [License](#license)

---

## What is in here

This repository holds the code behind Section 6 of the review. It covers two benchmarks, and the full workflow for each is scripted end to end.

| | **Flat beam** (`flat_beam/`) | **Shallow curved beam** (`curved_beam/`) |
|---|---|---|
| Structure | Clamped–clamped, L = 228.6 mm, 12.7 × 0.787 mm section | Same span and section, midspan rise h = 3.148 mm (h/t = 4) |
| Reference model | 40 two-node corotational beam elements | 40 elements, Δt = 1.953 µs |
| Retained modes | 1, 3, 5 | S1, S2, S3 (symmetric) |
| Nonlinearity | Cubic (membrane stretching) | Quadratic **and** cubic: the even-order force dominates |
| Reduced models | M0, M1, M2, M3, M4 | M0, M1, M3 |
| Held-out cases | T1–T6, T8 (free releases and random pressure) | C1–C5 (sign combinations of S1/S2, plus a 1.5× energy case) |
| Run time | ≈ 6 h (5 workers) | ≈ 5 h (5 workers) |

**Model families**

| Model | Method | Trained on |
|---|---|---|
| **M0** | Linear modal model | – |
| **M1** | Implicit condensation and expansion; quadratic + cubic force | Static solutions under random modal loads |
| **M2** | Enforced displacement with 6 dual modes; quadratic + cubic force | Static solutions and force evaluations |
| **M3** | Degree-5 polynomial regression of modal accelerations | Free-release trajectories |
| **M4** | Operator inference: linear stiffness and damping, quadratic and cubic terms | Free-release trajectories |

Each fitted model is built at two training budgets with five replicates each.

## Headline results

<table>
<tr>
<td width="55%" valign="top">

**Flat beam.** Mode error (%): ranges of replicate medians.

| Model | T1–T5b | T6 |
|---|---|---|
| M0 | 23.7–104 | 13.6–99.6 |
| M1 | 0.19–2.4 | 0.71–3.8 |
| M2 | 0.0029–1.5 | 0.056–0.33 |
| M3 | 0.00009–0.016 | failed (all 10 fits) |
| M4 | 0.030–1.8 | 9.2–32.0 |

In case T2, the combined displacement-field error was **0.032%**, while the weakly excited mode 5 was in error by **1.5%** of its own peak. A small overall error can hide a poorly predicted mode.

**Curved beam.** All 105 reduced-model runs completed. Ordering M3 < M1 < M0 was resolved in every case and mode (M0 21–60%, M1 0.12–1.10%, M3 ≤ 0.49%).

</td>
<td width="45%" valign="top">

<img src="docs/signed_reach.png" alt="Signed versus absolute reach for the curved beam"/>

<sub><b>Signed vs absolute reach.</b> An absolute coverage measure (x-axis) can say a test stays inside the training range while one side of a coordinate goes beyond it (shaded region). Two such one-sided excursions occurred on the curved beam.</sub>

</td>
</tr>
</table>

## Repository layout

```text
surrogate-nl-transient-roms/
├── flat_beam/            # Flat clamped–clamped beam benchmark (Sections 6.1–6.7)
│   ├── common.py         #   reference model, cases, start states, integration, measures
│   ├── rom.py            #   reduced models M0–M4
│   ├── stage0_*.py       #   start states, convergence, gates
│   ├── stage1_*.py       #   settings, training data, model selection, checks
│   ├── stage2*.py        #   held-out evaluation, corrected re-runs, diagnostics
│   ├── freeze_manifest.py, verify_manifests.py
│   └── stage1_settings.json, stage2_settings.json
├── curved_beam/          # Shallow curved beam benchmark (Section 6.8)
│   ├── curved.py         #   geometry, reference model, cases, measures
│   ├── rom_curved.py     #   reduced models M0, M1, M3
│   ├── stageP_*.py       #   rise screening and timing (Supplementary Fig. S2)
│   ├── stage0.py, stage1_*.py, stage2.py, stage3_*.py
│   ├── _boot/sitecustomize.py   # BLAS preload for worker processes
│   └── stage1_settings.json
├── figures/              # Scripts for the manuscript figures
└── docs/                 # Images used in this README
```

## Installation

The finite element and ROM engines come from a separate repository, pinned to one commit:

```bash
# Python 3.10
pip install "git+https://github.com/abhi2k16/fea-rom-computation-suite@25705ea#subdirectory=fea_engine"
pip install "git+https://github.com/abhi2k16/fea-rom-computation-suite@25705ea#subdirectory=rom_engine"
pip install numpy==1.26.4 scipy==1.15.3 matplotlib==3.10.0 openpyxl==3.1.5 pyvista==0.49.1
```

<details>
<summary><b>Tested environment</b></summary>

| Package | Version |
|---|---|
| Python | 3.10.18 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| matplotlib | 3.10.0 |
| pyvista | 0.49.1 (geometry figures only) |
| openpyxl | 3.1.5 (evidence-map figures only) |

</details>

## Workflow

Both benchmarks follow the same staged design. Model settings are fixed and hashed **before** any held-out case is run.

```mermaid
flowchart LR
    P["Stage P<br/>screening<br/><i>(curved only)</i>"] --> S0["Stage 0<br/>start states,<br/>convergence, gates"]
    S0 --> S1["Stage 1<br/>training data,<br/>model selection"]
    S1 --> F{{"Freeze<br/>SHA-256 manifest"}}
    F --> S2["Stage 2<br/>held-out<br/>evaluation"]
    S2 --> S3["Stage 3<br/>figures and<br/>post hoc checks"]
    F -. "verified before<br/>and after" .-> S2
```

## Running the flat beam

Run from inside `flat_beam/`, in this order:

```bash
cd flat_beam
python stage0_states.py
python stage0_convergence.py main
python stage0_gates.py
python stage1_settings.py
python stage1_data.py
python stage1_select.py static
python stage1_select.py select
python stage1_select.py freeze
python stage1_checks.py
python freeze_manifest.py

# held-out evaluation
python stage2.py spec
python stage2.py dev
python stage2.py manifest
python stage2.py reference
python stage2.py reduced
python stage2.py timing
python stage2.py analyse

# corrected integrator re-runs and the finer T6 reference
python stage2_corrected.py manifest
python stage2_corrected.py verify
python stage2_corrected.py rerun
python stage2_corrected.py t6ref
python stage2_corrected.py t6rom
python stage2_corrected.py merge

python stage2_diagnostic.py
python verify_manifests.py
```

## Running the curved beam

Run from inside `curved_beam/`. Put `_boot` on `PYTHONPATH` so every worker process loads BLAS the same way:

```bash
cd curved_beam
export PYTHONPATH=_boot          # PowerShell: $env:PYTHONPATH = "_boot"

# Stage P: choice of rise (Supplementary Fig. S2)
python stageP_checks.py
python stageP_sweep.py
python stageP_timing.py
python stageP_figure.py

# Stages 0-1
python stage0.py states
python stage0.py runs
python stage0.py gates
python stage0.py finer
python stage1_settings.py
python stage1_data.py
python stage1_select.py static
python stage1_select.py select
python stage1_select.py freeze
python stage1_checks.py
python freeze_manifest.py write

# Stage 2: held-out evaluation (verifies the freeze manifest before and after)
python stage2.py

# Stage 3: figure, table and even/odd force check
python stage3_figures.py
python stage3_even_force.py
```

> [!TIP]
> Curved-beam Stage 2 keeps runs that already have output files, so an interrupted evaluation can be restarted with the same command.

## Reproducing the manuscript figures

| Figure | Output | Script |
|---|---|---|
| 1 | `study_selection.pdf` | `figures/make_study_selection.py` |
| 2 | `evidence_map.pdf` | `figures/make_evidence_map.py` |
| 3 | `mixture_test.pdf` | `figures/make_mixture_figure.py` |
| 4 | `beam_geometry.pdf` | `figures/make_geometry_figure.py` |
| 5 | `illustration_t2.pdf` | `figures/make_t2_figure.py` |
| 6 | `t2_strain.pdf` | `figures/make_strain_figure.py` |
| 7 | `mode_error.pdf` | `figures/make_mode_error_figure.py` |
| 8 | `curved_beam_geometry.pdf` | `figures/make_curved_beam_geometry.py` |
| 9 | `curved_beam.pdf` | `curved_beam/stage3_figures.py` |
| S1 | `t6_m3_diagnostic.pdf` | `figures/make_t6_m3_diagnostic.py` |
| S2 | `curved_rise_sweep.pdf` | `curved_beam/stageP_figure.py` |

Figures 5–7 and S1 read the flat-beam results, and Figures 1 and 2 read the review's data-extraction workbook. Download both from the [data archive](#data) first.

## Reproducibility and integrity checks

- **Frozen settings.** Each benchmark writes a SHA-256 manifest of its scripts, settings and trained models before held-out testing. Stage 2 verifies the manifest before and after the held-out runs. Run `verify_manifests.py` (flat) or `freeze_manifest.py verify` (curved) to check them yourself.
- **Re-run.** The flat-beam workflow was re-run from scratch, and every result was identical to the original run.
- **Resolution rule.** Two methods are called different only when their error gap exceeds five times the reference's time-step change *and* the replicate spread. Smaller differences are reported as unresolved.
- **Single-threaded BLAS.** Worker processes use one BLAS thread each (curved beam: preloaded via `_boot/sitecustomize.py`).

## Data

The complete results (reference trajectories, trained models and per-run outputs, about 1.1 GB) are archived on Zenodo:

> **DOI:** `10.5281/zenodo.XXXXXXX` *(to be added)*

Unpack the archive so that each `results/` folder sits inside its benchmark folder (`flat_beam/results/`, `curved_beam/results/`).

## Citation

If you use this code, please cite the review:

```bibtex
@article{surrogate_nl_transient_review,
  title   = {Surrogate-assisted reduced-order models for geometrically nonlinear structural transients: A review},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]},
  doi     = {[DOI]}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
