"""Ablation plots from results/metrics.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_CSV = PROJECT_ROOT / "results" / "metrics.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

CATEGORY_COLORS = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c"}
CATEGORY_LABELS = {
    "A": "A — small globular",
    "B": "B — disordered",
    "C": "C — ligand binding",
}
METRICS = {
    "tm_score": {"ylabel": "TM-score (higher is better)", "better": "up"},
    "clash_score": {"ylabel": "Clash score / 1000 atoms (lower is better)", "better": "down"},
    "ss_accuracy": {"ylabel": "Secondary-structure accuracy (higher is better)", "better": "up"},
}


def load_ablation(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["run_type"] == "ablation"].copy()
    for col in ("tm_score", "clash_score", "ss_accuracy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["T"] = df["T"].astype(int)
    return df


def plot_metric_vs_T(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    agg = (df.groupby(["category", "T"])[metric]
             .agg(["mean", "std", "count"])
             .reset_index())
    for cat, sub in agg.groupby("category"):
        sub = sub.sort_values("T")
        ax.errorbar(
            sub["T"], sub["mean"],
            yerr=sub["std"].fillna(0),
            marker="o", markersize=8, capsize=3, linewidth=2,
            color=CATEGORY_COLORS.get(cat, "grey"),
            label=CATEGORY_LABELS.get(cat, cat),
        )
    ax.set_xlabel("Denoising steps (T)")
    ax.set_ylabel(METRICS[metric]["ylabel"])
    ax.set_xticks(sorted(df["T"].unique()))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_normalized_summary(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    markers = {"tm_score": "o", "clash_score": "s", "ss_accuracy": "^"}

    agg = (df.groupby(["T"])[list(METRICS.keys())].mean().reset_index())
    T_values = sorted(agg["T"].tolist())
    T_max = max(T_values)

    for metric in METRICS:
        y = agg.sort_values("T")[metric].values
        y_max = agg[agg["T"] == T_max][metric].values[0]
        if METRICS[metric]["better"] == "up":
            y_norm = y / y_max
        else:
            y_norm = y_max / y
        ax.plot(
            agg.sort_values("T")["T"], y_norm,
            marker=markers[metric], markersize=9, linewidth=2,
            label=metric.replace("_", " "),
        )

    ax.axhline(1.0, linestyle=":", color="grey", alpha=0.5)
    ax.set_xlabel("Denoising steps (T)")
    ax.set_ylabel(f"Metric value (normalized to T={T_max})")
    ax.set_xticks(T_values)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Differential degradation — which metric falls fastest?")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  wrote {out_path}")


def min_viable_T(df: pd.DataFrame, tolerance: float = 0.1) -> pd.DataFrame:
    rows = []
    for pdb_id, g in df.groupby("pdb_id"):
        g = g.groupby("T")["tm_score"].mean().reset_index().sort_values("T")
        if g.empty:
            continue
        base = g[g["T"] == g["T"].max()]["tm_score"].values[0]
        if np.isnan(base):
            continue
        threshold = (1 - tolerance) * base
        viable = g[g["tm_score"] >= threshold]
        rows.append({
            "pdb_id": pdb_id,
            "tm_at_T48": base,
            "min_viable_T": int(viable["T"].min()) if not viable.empty else None,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(METRICS_CSV))
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_context("talk")
    sns.set_style("white")

    df = load_ablation(Path(args.metrics))
    if df.empty:
        print("No ablation rows in metrics.csv — run run_ablation.sh first.")
        return

    plot_metric_vs_T(df, "tm_score",    FIG_DIR / "fig_ablation_tm.png")
    plot_metric_vs_T(df, "clash_score", FIG_DIR / "fig_ablation_clash.png")
    plot_metric_vs_T(df, "ss_accuracy", FIG_DIR / "fig_ablation_ss.png")
    plot_normalized_summary(df,         FIG_DIR / "fig_ablation_summary.png")

    print("\n== minimum viable T per protein (TM-score within 10% of T=48) ==")
    mv = min_viable_T(df)
    print(mv.to_string(index=False))
    mv.to_csv(FIG_DIR / "min_viable_T.csv", index=False)


if __name__ == "__main__":
    main()
