"""Trajectory plots from saved Boltz coordinate snapshots."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAJ_ROOT = PROJECT_ROOT / "results" / "trajectories"
METRICS_CSV = PROJECT_ROOT / "results" / "metrics.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
METADATA = json.loads((PROJECT_ROOT / "data" / "metadata.json").read_text())

CATEGORY_COLORS = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c"}


def atom_to_residue_map(final_pdb: Path) -> tuple[np.ndarray, np.ndarray]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(final_pdb.stem, str(final_pdb))
    res_idx_list: list[int] = []
    is_ca_list: list[int] = []
    model = next(structure.get_models())
    r_idx = -1
    for chain in model:
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            r_idx += 1
            for atom in residue:
                res_idx_list.append(r_idx)
                is_ca_list.append(1 if atom.get_name() == "CA" else 0)
        break
    return np.array(res_idx_list), np.array(is_ca_list, dtype=bool)


def load_trajectory(seed_dir: Path) -> tuple[list[int], np.ndarray] | None:
    traj_dir = seed_dir / "traj"
    files = sorted(traj_dir.glob("step_*.npy"))
    if not files:
        return None
    steps = [int(re.search(r"step_(\d+)\.npy", f.name).group(1)) for f in files]
    frames = np.stack([np.load(f) for f in files])
    if frames.ndim == 4:
        frames = frames[:, 0]
    return steps, frames


def _final_prediction_pdb(seed_dir: Path, pdb_id: str) -> Path | None:
    for p in (seed_dir / "boltz_out").glob(
        f"boltz_results_{pdb_id}/predictions/{pdb_id}/*_model_0.pdb"
    ):
        return p
    return None


def per_residue_rmsd(frames: np.ndarray, res_idx: np.ndarray) -> np.ndarray:
    final = frames[-1]
    n_res = int(res_idx.max()) + 1
    rmsd = np.zeros((frames.shape[0], n_res))
    for t in range(frames.shape[0]):
        per_atom_dist = np.linalg.norm(frames[t] - final, axis=-1)
        for r in range(n_res):
            m = res_idx == r
            if m.any():
                rmsd[t, r] = np.sqrt(np.mean(per_atom_dist[m] ** 2))
    return rmsd


def plot_heatmap(pdb_id: str, steps: list[int], rmsd: np.ndarray,
                 out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(rmsd.T, aspect="auto", cmap="viridis",
                   extent=(min(steps), max(steps), rmsd.shape[1], 0))
    ax.set_xlabel("Denoising step")
    ax.set_ylabel("Residue index")
    cat = METADATA.get(pdb_id, {}).get("category", "?")
    desc = METADATA.get(pdb_id, {}).get("description", pdb_id)
    ax.set_title(f"{pdb_id} [Cat {cat}] — per-residue RMSD to final\n{desc}",
                 fontsize=11)
    plt.colorbar(im, ax=ax, label="RMSD to final (Å)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_curves_for_protein(pdb_id: str, metrics: pd.DataFrame,
                            out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    metric_info = [
        ("tm_score",    "TM-score",         axes[0], "up"),
        ("clash_score", "Clash / 1000",     axes[1], "down"),
        ("ss_accuracy", "SS accuracy",      axes[2], "up"),
    ]
    for metric, label, ax, _ in metric_info:
        g = (metrics.groupby("step")[metric]
                   .agg(["mean", "std"]).reset_index().sort_values("step"))
        ax.errorbar(g["step"], g["mean"], yerr=g["std"].fillna(0),
                    marker="o", capsize=3)
        ax.set_xlabel("Step")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{pdb_id} trajectory metrics", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_category_convergence(metrics_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    panels = [
        ("tm_score",    "TM-score",       axes[0], "up"),
        ("clash_score", "Clash / 1000",   axes[1], "down"),
        ("ss_accuracy", "SS accuracy",    axes[2], "up"),
    ]

    for metric, label, ax, direction in panels:
        for cat, sub in metrics_df.groupby("category"):
            g = (sub.groupby("step")[metric]
                    .agg(["mean", "std"]).reset_index().sort_values("step"))
            if g.empty:
                continue
            y = g["mean"].values.astype(float)
            if direction == "down":
                y = -y
            y0, yN = y[0], y[-1]
            if yN - y0 == 0:
                y_norm = np.zeros_like(y)
            else:
                y_norm = (y - y0) / (yN - y0)
            ax.plot(g["step"], y_norm,
                    marker="o", color=CATEGORY_COLORS.get(cat, "grey"),
                    label=f"Cat {cat}")
            ax.fill_between(
                g["step"],
                y_norm - (g["std"] / (abs(yN - y0) + 1e-6)).fillna(0),
                y_norm + (g["std"] / (abs(yN - y0) + 1e-6)).fillna(0),
                alpha=0.15, color=CATEGORY_COLORS.get(cat, "grey"),
            )
        ax.axhline(1.0, linestyle=":", color="grey", alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel(f"{label} (normalized)")
        ax.grid(alpha=0.3)
        if metric == "tm_score":
            ax.legend(frameon=False)
    fig.suptitle("Global (TM) vs local (clash) vs mid-scale (SS) convergence",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(METRICS_CSV))
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_context("talk")
    sns.set_style("white")

    if TRAJ_ROOT.exists():
        for pdb_dir in sorted(TRAJ_ROOT.iterdir()):
            if not pdb_dir.is_dir():
                continue
            pdb_id = pdb_dir.name
            seed0 = pdb_dir / "seed0"
            if not seed0.exists():
                continue
            loaded = load_trajectory(seed0)
            if loaded is None:
                continue
            steps, frames = loaded
            final_pdb = _final_prediction_pdb(seed0, pdb_id)
            if final_pdb is None:
                print(f"  {pdb_id}: no final prediction PDB found; skipping heatmap")
                continue
            res_idx, _is_ca = atom_to_residue_map(final_pdb)
            if frames.shape[1] < len(res_idx):
                print(f"  {pdb_id}: .npy has fewer atoms than PDB "
                      f"({frames.shape[1]} vs {len(res_idx)}); skipping heatmap")
                continue
            frames = frames[:, :len(res_idx), :]
            rmsd = per_residue_rmsd(frames, res_idx)
            plot_heatmap(pdb_id, steps, rmsd,
                         FIG_DIR / f"fig_trajectory_heatmap_{pdb_id}.png")
            print(f"  heatmap for {pdb_id}")
    else:
        print(f"No trajectories yet at {TRAJ_ROOT}")

    mcsv = Path(args.metrics)
    if not mcsv.exists():
        print("No metrics.csv yet — skipping metric plots.")
        return
    df = pd.read_csv(mcsv)
    df = df[df["run_type"] == "trajectory"].copy()
    for col in ("tm_score", "clash_score", "ss_accuracy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["step"] = df["step"].astype(int)
    if df.empty:
        print("No trajectory rows in metrics.csv.")
        return

    for pdb_id, sub in df.groupby("pdb_id"):
        plot_curves_for_protein(
            pdb_id, sub, FIG_DIR / f"fig_trajectory_curves_{pdb_id}.png")
        print(f"  curves for {pdb_id}")

    plot_category_convergence(df, FIG_DIR / "fig_trajectory_summary.png")
    print(f"  wrote {FIG_DIR/'fig_trajectory_summary.png'}")


if __name__ == "__main__":
    main()
