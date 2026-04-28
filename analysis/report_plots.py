"""Generate report figures and LaTeX tables."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_CSV = PROJECT_ROOT / "results" / "metrics.csv"
METADATA_JSON = PROJECT_ROOT / "data" / "metadata.json"
TRAJ_ROOT = PROJECT_ROOT / "results" / "trajectories"
OUT_DIR = PROJECT_ROOT / "results" / "report_figures"

CATEGORY_NAMES = {
    "A": "Globular",
    "B": "Disordered",
    "C": "Ligand-binding",
}
CATEGORY_COLORS = {
    "A": "#2563EB",
    "B": "#DC2626",
    "C": "#059669",
}
PANEL_ORDER = [
    "10AF", "22FG", "22FX", "28VW",
    "21DC", "9NFH", "9VYY", "9W4W",
    "11IF", "11QE", "12AK", "23SI",
]
METRICS = [
    ("tm_score", "TM-score", "viridis", False),
    ("clash_score", "Clash score / 1000 atoms", "magma", True),
    ("ss_accuracy", "Secondary-structure accuracy", "viridis", False),
]
REPRESENTATIVE_HEATMAPS = ["22FG", "9NFH", "12AK"]


def load_inputs() -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    df = pd.read_csv(METRICS_CSV)
    for col in ("tm_score", "clash_score", "ss_accuracy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    metadata = json.loads(METADATA_JSON.read_text())
    return df, metadata


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        dpi = 300 if suffix == "png" else None
        fig.savefig(OUT_DIR / f"{stem}.{suffix}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def latex_escape(value: object) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def write_dataset_tables(metadata: dict[str, dict[str, object]]) -> None:
    rows = []
    for pdb_id in PANEL_ORDER:
        item = metadata[pdb_id]
        rows.append(
            {
                "PDB": pdb_id,
                "Category": f"{item['category']} ({CATEGORY_NAMES[item['category']]})",
                "Length": item.get("length"),
                "Resolution": item.get("resolution"),
                "Deposited": item.get("deposit_date"),
                "Method": item.get("method"),
                "Signal": item.get("fold_or_signal"),
                "Ligand": item.get("ligand") or "-",
                "Description": item.get("description"),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "table_dataset_summary.csv", index=False)

    lines = [
        r"\begin{tabular}{lllrrll}",
        r"\toprule",
        r"PDB & Cat. & Signal / ligand & Length & Res. (\AA) & Deposited & Description \\",
        r"\midrule",
    ]
    for row in rows:
        signal = row["Signal"]
        if row["Ligand"] != "-":
            signal = f"{signal}; {row['Ligand']}"
        lines.append(
            " & ".join(
                [
                    latex_escape(row["PDB"]),
                    latex_escape(row["Category"]),
                    latex_escape(signal),
                    latex_escape(row["Length"]),
                    latex_escape(row["Resolution"]),
                    latex_escape(row["Deposited"]),
                    latex_escape(row["Description"]),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUT_DIR / "table_dataset_summary.tex").write_text("\n".join(lines))


def write_workflow_tikz() -> None:
    text = r"""% Requires:
% \usepackage{tikz}
% \usetikzlibrary{arrows.meta,positioning}
\begin{figure}[t]
\centering
\begin{tikzpicture}[
  node distance=1.0cm,
  box/.style={
    draw,
    rounded corners=2pt,
    align=center,
    minimum width=3.1cm,
    minimum height=1.15cm,
    font=\small
  },
  arrow/.style={-{Latex[length=2.4mm]}, thick}
]
\node[box] (data) {\textbf{12 recent PDB proteins}\\3 categories; 4 proteins each};
\node[box, right=of data] (ablation) {\textbf{Step-count ablation}\\$T\in\{5,10,20,48\}$; 3 seeds};
\node[box, right=of ablation] (traj) {\textbf{Trajectory hook}\\full $T=48$; save every 4 steps};
\node[box, right=of traj] (metrics) {\textbf{Evaluation}\\TM-score, clash score, SS accuracy};

\draw[arrow] (data) -- (ablation);
\draw[arrow] (ablation) -- (traj);
\draw[arrow] (traj) -- (metrics);
\end{tikzpicture}
\caption{Experimental workflow. The ablation experiment scores final predictions from shortened denoising runs, while the trajectory experiment scores saved intermediate coordinates from full $T=48$ runs.}
\label{fig:workflow}
\end{figure}
"""
    (OUT_DIR / "fig_report_workflow_tikz.tex").write_text(text)


def format_mean_std(mean: float, std: float, digits: int) -> str:
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def write_ablation_tables(df: pd.DataFrame) -> None:
    ablation = df[df["run_type"] == "ablation"].copy()
    grouped = (
        ablation.groupby(["category", "T"])
        .agg(
            tm_mean=("tm_score", "mean"),
            tm_std=("tm_score", "std"),
            clash_mean=("clash_score", "mean"),
            clash_std=("clash_score", "std"),
            ss_mean=("ss_accuracy", "mean"),
            ss_std=("ss_accuracy", "std"),
        )
        .reset_index()
        .sort_values(["category", "T"])
    )
    grouped.to_csv(OUT_DIR / "table_ablation_category_summary.csv", index=False)

    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Category & $T$ & TM-score & Clash score & SS accuracy \\",
        r"\midrule",
    ]
    for row in grouped.itertuples(index=False):
        lines.append(
            " & ".join(
                [
                    latex_escape(f"{row.category} ({CATEGORY_NAMES[row.category]})"),
                    str(int(row.T)),
                    format_mean_std(row.tm_mean, row.tm_std, 3),
                    format_mean_std(row.clash_mean, row.clash_std, 1),
                    format_mean_std(row.ss_mean, row.ss_std, 3),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUT_DIR / "table_ablation_category_summary.tex").write_text("\n".join(lines))

    records = []
    for pdb_id in PANEL_ORDER:
        sub = ablation[ablation["pdb_id"] == pdb_id]
        tm_by_t = sub.groupby("T")["tm_score"].mean().sort_index()
        final_tm = float(tm_by_t.loc[48])
        threshold = 0.9 * final_tm
        viable = tm_by_t[tm_by_t >= threshold]
        records.append(
            {
                "pdb_id": pdb_id,
                "category": sub["category"].iloc[0],
                "final_tm": final_tm,
                "threshold": threshold,
                "min_viable_T": int(viable.index.min()) if not viable.empty else None,
            }
        )
    min_table = pd.DataFrame(records)
    min_table.to_csv(OUT_DIR / "table_min_viable_T.csv", index=False)

    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"PDB & Category & Mean TM at $T=48$ & 90\% threshold & Minimum viable $T$ \\",
        r"\midrule",
    ]
    for row in min_table.itertuples(index=False):
        lines.append(
            " & ".join(
                [
                    latex_escape(row.pdb_id),
                    latex_escape(f"{row.category} ({CATEGORY_NAMES[row.category]})"),
                    f"{row.final_tm:.3f}",
                    f"{row.threshold:.3f}",
                    latex_escape(row.min_viable_T),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUT_DIR / "table_min_viable_T.tex").write_text("\n".join(lines))


def atom_to_residue_map(final_pdb: Path) -> tuple[np.ndarray, np.ndarray]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(final_pdb.stem, str(final_pdb))
    res_idx_list: list[int] = []
    is_ca_list: list[bool] = []
    model = next(structure.get_models())
    r_idx = -1
    for chain in model:
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            r_idx += 1
            for atom in residue:
                res_idx_list.append(r_idx)
                is_ca_list.append(atom.get_name() == "CA")
        break
    return np.array(res_idx_list), np.array(is_ca_list, dtype=bool)


def load_trajectory(pdb_id: str, seed: int = 0) -> tuple[list[int], np.ndarray, Path]:
    seed_dir = TRAJ_ROOT / pdb_id / f"seed{seed}"
    traj_files = sorted((seed_dir / "traj").glob("step_*.npy"))
    if not traj_files:
        raise FileNotFoundError(f"No trajectory snapshots for {pdb_id} seed{seed}")
    steps = [int(re.search(r"step_(\d+)\.npy", path.name).group(1)) for path in traj_files]
    frames = np.stack([np.load(path) for path in traj_files])
    if frames.ndim == 4:
        frames = frames[:, 0]
    final_pdbs = list(
        (seed_dir / "boltz_out").glob(
            f"boltz_results_{pdb_id}/predictions/{pdb_id}/*_model_0.pdb"
        )
    )
    if not final_pdbs:
        raise FileNotFoundError(f"No final PDB for {pdb_id} seed{seed}")
    return steps, frames, final_pdbs[0]


def per_residue_rmsd(frames: np.ndarray, res_idx: np.ndarray) -> np.ndarray:
    final = frames[-1]
    n_res = int(res_idx.max()) + 1
    out = np.zeros((frames.shape[0], n_res), dtype=float)
    for frame_i in range(frames.shape[0]):
        per_atom = np.linalg.norm(frames[frame_i] - final, axis=-1)
        for res_i in range(n_res):
            mask = res_idx == res_i
            out[frame_i, res_i] = float(np.sqrt(np.mean(per_atom[mask] ** 2)))
    return out


def plot_representative_heatmaps(metadata: dict[str, dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True)
    vmax = 0.0
    heatmaps: list[tuple[str, list[int], np.ndarray]] = []
    for pdb_id in REPRESENTATIVE_HEATMAPS:
        steps, frames, final_pdb = load_trajectory(pdb_id, seed=0)
        res_idx, _ = atom_to_residue_map(final_pdb)
        frames = frames[:, : len(res_idx), :]
        rmsd = per_residue_rmsd(frames, res_idx)
        vmax = max(vmax, float(np.nanpercentile(rmsd, 95)))
        heatmaps.append((pdb_id, steps, rmsd))

    for ax, (pdb_id, steps, rmsd) in zip(axes, heatmaps):
        meta = metadata[pdb_id]
        im = ax.imshow(
            rmsd.T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            extent=(min(steps), max(steps), rmsd.shape[1], 0),
        )
        ax.set_title(
            f"{pdb_id} ({meta['category']}: {CATEGORY_NAMES[meta['category']]})\n{meta['description']}",
            fontsize=10.5,
        )
        ax.set_xlabel("Denoising step")
        ax.set_ylabel("Residue index")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("RMSD to final prediction (Angstrom)")
    fig.suptitle("Representative per-residue convergence during full T=48 trajectories", fontsize=15, y=1.02)
    save_figure(fig, "fig_report_representative_heatmaps")


def kabsch_align(coords: np.ndarray, target: np.ndarray) -> np.ndarray:
    coords_center = coords.mean(axis=0)
    target_center = target.mean(axis=0)
    x = coords - coords_center
    y = target - target_center
    cov = x.T @ y
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    correction = np.diag([1.0, 1.0, d])
    rotation = u @ correction @ vt
    return x @ rotation + target_center


def set_equal_3d_axes(ax, coords: np.ndarray) -> None:
    mins = np.percentile(coords, 2, axis=0)
    maxs = np.percentile(coords, 98, axis=0)
    center = (mins + maxs) / 2
    radius = float((maxs - mins).max() / 2) * 1.05
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def plot_structural_snapshots(pdb_id: str = "12AK", seed: int = 0) -> None:
    steps, frames, final_pdb = load_trajectory(pdb_id, seed=seed)
    _res_idx, is_ca = atom_to_residue_map(final_pdb)
    frames = frames[:, : len(is_ca), :]
    ca_frames = frames[:, is_ca, :]
    target = ca_frames[-1]
    selected_steps = [0, 24, 32, 44]
    step_to_index = {step: i for i, step in enumerate(steps)}

    aligned = {}
    for step in selected_steps:
        coords = ca_frames[step_to_index[step]]
        aligned[step] = kabsch_align(coords, target)
    fig = plt.figure(figsize=(12.5, 3.8))
    for i, step in enumerate(selected_steps, start=1):
        ax = fig.add_subplot(1, 4, i, projection="3d")
        coords = aligned[step]
        color = "#38BDF8" if step < 36 else "#059669"
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], s=12, color=color, alpha=0.88)
        if step >= 32:
            ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="#0F172A", alpha=0.35, linewidth=1.0)
        set_equal_3d_axes(ax, coords)
        ax.set_title(f"step {step}", fontsize=12, fontweight="bold")
        ax.set_axis_off()
        ax.view_init(elev=18, azim=-58)
    fig.suptitle(f"Static CA-coordinate snapshots from {pdb_id} seed {seed} (auto-framed per step)", fontsize=15, y=1.0)
    save_figure(fig, "fig_report_structural_snapshots")


def plot_endpoint_plddt() -> None:
    records = []
    for path in sorted((PROJECT_ROOT / "results" / "ablation").glob("*/T*_seed*/boltz_results_*/predictions/*/plddt_*_model_0.npz")):
        parts = path.parts
        pdb_id = parts[parts.index("ablation") + 1]
        t_seed = parts[parts.index(pdb_id) + 1]
        match = re.match(r"T(\d+)_seed(\d+)", t_seed)
        if not match:
            continue
        values = np.load(path)["plddt"]
        records.append(
            {
                "pdb_id": pdb_id,
                "category": json.loads(METADATA_JSON.read_text())[pdb_id]["category"],
                "T": int(match.group(1)),
                "seed": int(match.group(2)),
                "mean_plddt": float(np.mean(values)),
            }
        )
    if not records:
        return
    plddt = pd.DataFrame(records)
    summary = (
        plddt.groupby(["category", "T"], as_index=False)["mean_plddt"]
        .agg(["mean", "std"])
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for category in ["A", "B", "C"]:
        sub = summary[summary["category"] == category].sort_values("T")
        ax.errorbar(
            sub["T"],
            sub["mean"],
            yerr=sub["std"].fillna(0),
            marker="o",
            linewidth=2,
            capsize=3,
            color=CATEGORY_COLORS[category],
            label=CATEGORY_NAMES[category],
        )
    ax.set_xlabel("Denoising steps (T)")
    ax.set_ylabel("Final prediction mean pLDDT")
    ax.set_xticks([5, 10, 20, 48])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("Endpoint pLDDT across ablation runs")
    fig.text(
        0.5,
        -0.03,
        "Note: pLDDT was saved only for final predictions, not intermediate trajectory snapshots.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    save_figure(fig, "fig_report_endpoint_plddt_optional")


def write_report_index() -> None:
    text = """# Report Figure Outputs

Main report assets:
- `fig_report_workflow_tikz.tex`: LaTeX/TikZ methods schematic.
- `table_dataset_summary.tex`: LaTeX dataset table.
- `table_ablation_category_summary.tex`: category-level ablation summary.
- `table_min_viable_T.tex`: per-protein minimum viable T summary.
- `fig_report_representative_heatmaps.pdf`: one per-residue heatmap per category.
- `fig_report_structural_snapshots.pdf`: static coordinate snapshots from 12AK seed 0.

Optional appendix asset:
- `fig_report_endpoint_plddt_optional.pdf`: final-prediction pLDDT vs T.

Presentation plots remain in `results/figures/`.

Old report-only plot files are removed on regeneration.
"""
    (OUT_DIR / "README.md").write_text(text)


def remove_deprecated_outputs() -> None:
    for stem in ("fig_report_workflow", "fig_report_ablation_per_protein"):
        for suffix in ("pdf", "png"):
            path = OUT_DIR / f"{stem}.{suffix}"
            if path.exists():
                path.unlink()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, metadata = load_inputs()
    remove_deprecated_outputs()
    write_dataset_tables(metadata)
    write_workflow_tikz()
    write_ablation_tables(df)
    plot_representative_heatmaps(metadata)
    plot_structural_snapshots()
    plot_endpoint_plddt()
    write_report_index()
    print(f"Wrote report assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
