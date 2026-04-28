# Inside the Fold: Analyzing Boltz-2's Geometric Diffusion Module

This is the code repo for my ML2 project on Boltz-2 denoising. The report has
the interpretation and final discussion. This repo is more about the actual
pipeline I built: finding proteins, making Boltz inputs, running the
experiments, and scoring the outputs.

Raw Boltz output folders are not included because they are large, but the
scripts here are the pieces needed to recreate them.

## Code Map

```text
scripts/
  fetch_candidates.py
  prepare_inputs.py
  run_ablation.sh
  run_trajectory.sh
  compute_metrics.py

analysis/
  ablation_analysis.py
  trajectory_analysis.py
  presentation_plots.py

data/
  metadata.json
  candidates/final_candidates.csv
  inputs/
  proteins/

results/
  metrics.csv
  figures/

boltz/
  src/boltz/model/modules/diffusionv2.py
```

## What Each Part Does

### Candidate Search

`scripts/fetch_candidates.py` is the data sourcing script. It queries RCSB for
proteins in the three groups I used:

- globular proteins
- proteins with missing/disordered-region context
- ligand-binding proteins

It handles the filtering work: recent structures, one protein chain, length
bounds, resolution cutoff, no nucleic acid chains, standard residues, and
X-ray/cryo-EM entries. For the missing-region group, it checks RCSB
`UNOBSERVED_RESIDUE_XYZ` annotations. For the ligand group, it filters out
water-only hits and keeps entries with a ligand-like component.

The final selected proteins are stored in:

```text
data/candidates/final_candidates.csv
data/metadata.json
data/proteins/
```

### Boltz Input Files

`scripts/prepare_inputs.py` turns the selected proteins into Boltz-2 YAML files.
It pulls the canonical sequence from the RCSB FASTA endpoint instead of only
reading residues from the structure file. That detail matters because the
missing-region proteins are missing residues in the coordinate file by
definition.

The generated files are:

```text
data/inputs/<PDB_ID>.yaml
```

Each YAML uses `msa: empty`, so the experiment is focused on the diffusion
module rather than MSA generation.

### Ablation Runs

`scripts/run_ablation.sh` runs endpoint Boltz-2 predictions for each protein at:

```text
T = 5, 10, 20, 48
seeds = 0, 1, 2
```

The script is resume-safe. If a prediction already exists, it skips that run.

```bash
ACCELERATOR=gpu bash scripts/run_ablation.sh
```

### Trajectory Runs

`scripts/run_trajectory.sh` runs the full `T=48` setting, but it also sets
`BOLTZ_TRAJECTORY_DIR`. That environment variable turns on the trajectory logger
I added inside Boltz.

The saved files look like:

```text
step_000.npy, step_004.npy, ..., step_044.npy
```

Run it with:

```bash
ACCELERATOR=gpu bash scripts/run_trajectory.sh
```

### Metrics

`scripts/compute_metrics.py` scores both the endpoint predictions and the saved
trajectory snapshots against the experimental reference structures.

It computes:

- TM-score
- clash score
- three-class secondary-structure accuracy

The trajectory files are raw coordinate tensors, not PDBs. To score them, the
script temporarily puts those coordinates onto the atom order from the final
Boltz prediction.

The output is:

```text
results/metrics.csv
```

### Plot Scripts

The analysis scripts read `results/metrics.csv`.

- `analysis/ablation_analysis.py` makes ablation summaries.
- `analysis/trajectory_analysis.py` makes trajectory convergence plots and
  per-residue RMSD heatmaps.
- `analysis/presentation_plots.py` makes the Plotly figures I used for the
  class presentation.

```bash
python analysis/presentation_plots.py
```

## Boltz Change

I included the Boltz source directly so the repo is self-contained. The file I
changed is:

```text
boltz/src/boltz/model/modules/diffusionv2.py
```

The change is small: if `BOLTZ_TRAJECTORY_DIR` is set, the sampling loop saves
intermediate atom coordinates to that folder. If it is not set, Boltz runs
normally.

## Setup

Install the local Boltz copy and the analysis packages:

```bash
pip install -e "./boltz"
pip install numpy pandas biopython tmtools matplotlib seaborn plotly kaleido
```

Then use the scripts above to regenerate raw predictions, metrics, and figures.
