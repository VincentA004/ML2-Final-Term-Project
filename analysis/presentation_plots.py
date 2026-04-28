"""Build the presentation figures from results/metrics.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_CSV = PROJECT_ROOT / "results" / "metrics.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

CATEGORY_COLORS = {"A": "#2563EB", "B": "#DC2626", "C": "#059669"}
CATEGORY_TINTS = {"A": "rgba(37,99,235,0.14)", "B": "rgba(220,38,38,0.14)", "C": "rgba(5,150,105,0.14)"}
CATEGORY_NAMES = {
    "A": "Globular",
    "B": "Disordered",
    "C": "Ligand-binding",
}
PANEL_ORDER = [
    "10AF", "22FG", "22FX", "28VW",
    "21DC", "9NFH", "9VYY", "9W4W",
    "11IF", "11QE", "12AK", "23SI",
]
METRIC_LABELS = {
    "tm_score": "TM-score",
    "clash_score": "Clash score / 1000 atoms",
    "ss_accuracy": "Secondary-structure accuracy",
}
METRIC_DIRECTIONS = {
    "tm_score": "up",
    "clash_score": "down",
    "ss_accuracy": "up",
}


def load_metrics(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    for col in ("tm_score", "clash_score", "ss_accuracy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ablation = df[df["run_type"] == "ablation"].copy()
    ablation["T"] = ablation["T"].astype(int)

    trajectory = df[df["run_type"] == "trajectory"].copy()
    trajectory["step"] = trajectory["step"].astype(int)
    trajectory = trajectory[trajectory["step"] >= 0].copy()
    return ablation, trajectory


def apply_layout(fig: go.Figure, title: str, height: int, width: int) -> None:
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        height=height,
        width=width,
        font={"family": "Avenir Next, Avenir, Helvetica, Arial, sans-serif", "size": 15},
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 70, "r": 30, "t": 95, "b": 70},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(15,23,42,0.06)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(15,23,42,0.06)", zeroline=False)


def save_figure(fig: go.Figure, stem: str) -> None:
    html_path = FIG_DIR / f"{stem}.html"
    png_path = FIG_DIR / f"{stem}.png"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    try:
        fig.write_image(str(png_path), scale=2)
        print(f"wrote {html_path} and {png_path}")
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"wrote {html_path}")
        print(f"png export skipped for {stem}: {exc}")


def mean_std(df: pd.DataFrame, group_cols: list[str], metric: str) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values(group_cols)
    )
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def add_band(fig: go.Figure, x: pd.Series, mean: pd.Series, std: pd.Series,
             color_fill: str, row: int, col: int, showlegend: bool = False,
             name: str | None = None) -> None:
    upper = mean + std
    lower = mean - std
    fig.add_trace(
        go.Scatter(
            x=x,
            y=upper,
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=lower,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=color_fill,
            hoverinfo="skip",
            showlegend=showlegend,
            name=name,
        ),
        row=row,
        col=col,
    )


def build_tm_grid(trajectory: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=4,
        subplot_titles=PANEL_ORDER,
        vertical_spacing=0.11,
        horizontal_spacing=0.06,
    )

    tm_limits = trajectory["tm_score"].dropna()
    y_min = max(0.0, float(tm_limits.min()) - 0.05)
    y_max = min(1.0, float(tm_limits.max()) + 0.05)

    for index, pdb_id in enumerate(PANEL_ORDER):
        row = index // 4 + 1
        col = index % 4 + 1
        protein_df = trajectory[trajectory["pdb_id"] == pdb_id].copy()
        if protein_df.empty:
            continue

        summary = mean_std(protein_df, ["step"], "tm_score")
        final_tm = float(summary.loc[summary["step"] == summary["step"].max(), "mean"].iloc[0])
        threshold = 0.9 * final_tm

        add_band(fig, summary["step"], summary["mean"], summary["std"], "rgba(15,23,42,0.10)", row, col)
        fig.add_trace(
            go.Scatter(
                x=summary["step"],
                y=summary["mean"],
                mode="lines+markers",
                line={"color": CATEGORY_COLORS[protein_df["category"].iloc[0]], "width": 2.5},
                marker={"size": 6},
                name=pdb_id,
                showlegend=False,
                hovertemplate=f"{pdb_id}<br>step=%{{x}}<br>TM=%{{y:.3f}}<extra></extra>",
            ),
            row=row,
            col=col,
        )
        fig.add_hline(
            y=threshold,
            line={"color": "rgba(15,23,42,0.45)", "dash": "dash", "width": 1.4},
            row=row,
            col=col,
        )

        viable = summary[summary["mean"] >= threshold]
        if not viable.empty:
            first_step = int(viable["step"].iloc[0])
            first_val = float(viable["mean"].iloc[0])
            fig.add_trace(
                go.Scatter(
                    x=[first_step],
                    y=[first_val],
                    mode="markers",
                    marker={"size": 10, "symbol": "diamond", "color": "#F59E0B", "line": {"width": 1, "color": "#7C2D12"}},
                    showlegend=False,
                    hovertemplate=f"{pdb_id}<br>first 90% final TM at step={first_step}<br>TM={first_val:.3f}<extra></extra>",
                ),
                row=row,
                col=col,
            )

        fig.update_xaxes(title_text="Step" if row == 3 else None, tickmode="array", tickvals=sorted(summary["step"].unique()), row=row, col=col)
        fig.update_yaxes(title_text="TM-score" if col == 1 else None, range=[y_min, y_max], row=row, col=col)

    apply_layout(fig, "Per-Protein Convergence Across Denoising Steps", height=980, width=1380)
    fig.add_annotation(
        text="Dashed line = 90% of each protein's final mean TM-score",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.06,
        showarrow=False,
        font={"size": 13, "color": "#475569"},
    )
    return fig


def build_trajectory_aggregate(trajectory: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            "TM-score",
            "Clash score",
            "Secondary-structure accuracy",
        ],
        horizontal_spacing=0.08,
    )
    metrics = ["tm_score", "clash_score", "ss_accuracy"]

    for panel_index, metric in enumerate(metrics, start=1):
        for category in ["A", "B", "C"]:
            cat_df = trajectory[trajectory["category"] == category]
            summary = mean_std(cat_df, ["step"], metric)
            if summary.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=summary["step"],
                    y=summary["mean"],
                    mode="lines+markers",
                    line={"color": CATEGORY_COLORS[category], "width": 3},
                    marker={"size": 7},
                    name=CATEGORY_NAMES[category],
                    legendgroup=category,
                    showlegend=panel_index == 1,
                    hovertemplate=f"{CATEGORY_NAMES[category]}<br>step=%{{x}}<br>{METRIC_LABELS[metric]}=%{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=panel_index,
            )
        fig.update_xaxes(title_text="Denoising step", tickmode="array", tickvals=sorted(trajectory["step"].unique()), row=1, col=panel_index)
        fig.update_yaxes(title_text=METRIC_LABELS[metric], row=1, col=panel_index)

    apply_layout(fig, "Protein Folding Trajectories Over Denoising Steps", height=500, width=1500)
    return fig


def build_ablation_aggregate(ablation: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            "TM-score",
            "Clash score",
            "Secondary-structure accuracy",
        ],
        horizontal_spacing=0.08,
    )
    metrics = ["tm_score", "clash_score", "ss_accuracy"]

    for panel_index, metric in enumerate(metrics, start=1):
        for category in ["A", "B", "C"]:
            cat_df = ablation[ablation["category"] == category]
            summary = mean_std(cat_df, ["T"], metric)
            if summary.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=summary["T"],
                    y=summary["mean"],
                    mode="lines+markers",
                    line={"color": CATEGORY_COLORS[category], "width": 3},
                    marker={"size": 8},
                    name=CATEGORY_NAMES[category],
                    legendgroup=category,
                    showlegend=panel_index == 1,
                    hovertemplate=f"{CATEGORY_NAMES[category]}<br>T=%{{x}}<br>{METRIC_LABELS[metric]}=%{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=panel_index,
            )
        fig.update_xaxes(title_text="Denoising steps (T)", tickmode="array", tickvals=sorted(ablation["T"].unique()), row=1, col=panel_index)
        fig.update_yaxes(title_text=METRIC_LABELS[metric], row=1, col=panel_index)

    apply_layout(fig, "Protein Folding Score Over Denoising Steps", height=500, width=1500)
    return fig


def compute_min_viable_t_table(ablation: pd.DataFrame, tolerance: float = 0.10) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for pdb_id in PANEL_ORDER:
        protein_df = ablation[ablation["pdb_id"] == pdb_id]
        if protein_df.empty:
            continue
        tm_by_t = mean_std(protein_df, ["T"], "tm_score")
        final_t = int(tm_by_t["T"].max())
        final_tm = float(tm_by_t.loc[tm_by_t["T"] == final_t, "mean"].iloc[0])
        threshold = (1 - tolerance) * final_tm
        tm_by_t["reached_threshold"] = tm_by_t["mean"] >= threshold
        viable = tm_by_t[tm_by_t["reached_threshold"]]
        min_viable = int(viable["T"].iloc[0]) if not viable.empty else None
        category = protein_df["category"].iloc[0]
        for row in tm_by_t.itertuples(index=False):
            records.append(
                {
                    "pdb_id": pdb_id,
                    "category": category,
                    "T": int(row.T),
                    "mean_tm": float(row.mean),
                    "final_tm": final_tm,
                    "threshold": threshold,
                    "reached_threshold": bool(row.reached_threshold),
                    "min_viable_T": min_viable,
                }
            )

    mv = pd.DataFrame(records)
    if mv.empty:
        return mv
    mv["category_name"] = mv["category"].map(CATEGORY_NAMES)
    mv["pdb_order"] = mv["pdb_id"].map({pdb_id: idx for idx, pdb_id in enumerate(PANEL_ORDER)})
    return mv.sort_values(["pdb_order", "T"]).reset_index(drop=True)


def build_min_viable_t_dotplot(min_viable: pd.DataFrame) -> go.Figure:
    proteins = (
        min_viable[["pdb_id", "category", "category_name", "min_viable_T", "final_tm", "threshold", "pdb_order"]]
        .drop_duplicates("pdb_id")
        .sort_values("pdb_order")
        .copy()
    )
    category_positions = {"A": 0, "B": 1, "C": 2}
    proteins["x_pos"] = 0.0
    for category in ["A", "B", "C"]:
        mask = proteins["category"] == category
        offsets = np.linspace(-0.16, 0.16, int(mask.sum())) if mask.sum() > 1 else np.array([0.0])
        proteins.loc[mask, "x_pos"] = category_positions[category] + offsets
    fig = go.Figure()

    for category in ["A", "B", "C"]:
        sub = proteins[proteins["category"] == category]
        fig.add_trace(
            go.Scatter(
                x=sub["x_pos"],
                y=sub["min_viable_T"],
                mode="markers+text",
                text=sub["pdb_id"],
                textposition="top center",
                textfont={"size": 12, "color": "#334155"},
                marker={"color": CATEGORY_COLORS[category], "size": 15, "line": {"width": 1.5, "color": "white"}},
                name=CATEGORY_NAMES[category],
                showlegend=False,
                customdata=np.stack([sub["pdb_id"], sub["final_tm"], sub["threshold"]], axis=-1),
                hovertemplate=(
                    "%{customdata[0]}"
                    f"<br>{CATEGORY_NAMES[category]}"
                    "<br>minimum viable T=%{y}"
                    "<br>T=48 mean TM=%{customdata[1]:.3f}"
                    "<br>90% threshold=%{customdata[2]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    apply_layout(fig, "Minimum Viable Denoising Steps by Protein", height=620, width=1050)
    fig.update_xaxes(
        title_text="Protein category",
        tickmode="array",
        tickvals=[0, 1, 2],
        ticktext=[CATEGORY_NAMES[category] for category in ["A", "B", "C"]],
        range=[-0.55, 2.55],
    )
    fig.update_yaxes(
        title_text="Minimum viable T",
        tickmode="array",
        tickvals=[5, 10, 20, 48],
        range=[2, 52],
    )
    fig.update_layout(margin={"l": 80, "r": 35, "t": 145, "b": 80})
    fig.add_hline(
        y=20,
        line={"color": "rgba(15,23,42,0.35)", "dash": "dash", "width": 1.5},
        annotation_text="T=20 reference",
        annotation_position="top left",
        annotation_font={"size": 12, "color": "#64748B"},
    )
    fig.add_annotation(
        text="Criterion: smallest T where mean TM-score reaches at least 90% of that protein's T=48 mean TM-score",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.10,
        showarrow=False,
        font={"size": 13, "color": "#475569"},
    )
    return fig


def build_min_viable_t_cumulative(min_viable: pd.DataFrame) -> go.Figure:
    t_values = [5, 10, 20, 48]
    total_proteins = int(min_viable["pdb_id"].nunique())
    summary = (
        min_viable.groupby("T", as_index=False)["reached_threshold"]
        .sum()
        .rename(columns={"reached_threshold": "count"})
    )
    summary = (
        pd.DataFrame({"T": t_values})
        .merge(summary, on="T", how="left")
        .fillna({"count": 0})
    )
    summary["count"] = summary["count"].astype(int)
    summary["label"] = summary["count"].astype(str) + f"/{total_proteins}"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=summary["T"],
            y=summary["count"],
            mode="lines+markers+text",
            text=summary["label"],
            textposition=["bottom center", "top center", "top center", "top center"],
            textfont={"size": 15, "color": "#334155"},
            line={"color": CATEGORY_COLORS["A"], "width": 4, "shape": "linear"},
            marker={
                "size": 14,
                "color": ["#94A3B8", "#F59E0B", CATEGORY_COLORS["C"], CATEGORY_COLORS["C"]],
                "line": {"width": 2, "color": "white"},
            },
            customdata=np.stack([summary["label"]], axis=-1),
            hovertemplate="T=%{x}<br>proteins useful=%{customdata[0]}<extra></extra>",
            showlegend=False,
        )
    )

    apply_layout(fig, "Minimum Viable T Based on 90% TM-Score Threshold", height=560, width=980)
    fig.update_layout(margin={"l": 80, "r": 35, "t": 140, "b": 75})
    fig.update_xaxes(
        title_text="Denoising steps (T)",
        tickmode="array",
        tickvals=t_values,
    )
    fig.update_yaxes(
        title_text="Proteins reaching threshold",
        tickmode="array",
        tickvals=list(range(0, total_proteins + 1, 2)),
        range=[-0.8, total_proteins + 1.1],
    )
    fig.add_hline(
        y=total_proteins,
        line={"color": "rgba(15,23,42,0.25)", "dash": "dash", "width": 1.4},
    )
    fig.add_vrect(
        x0=19.2,
        x1=48.8,
        fillcolor="rgba(5,150,105,0.08)",
        line_width=0,
        layer="below",
    )
    fig.add_annotation(
        text="Threshold = mean TM-score at T ≥ 90% of that protein's T=48 mean TM-score",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.10,
        showarrow=False,
        font={"size": 13, "color": "#475569"},
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default=str(METRICS_CSV))
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ablation, trajectory = load_metrics(Path(args.metrics))

    if trajectory.empty:
        raise SystemExit("No trajectory rows found in metrics.csv")
    if ablation.empty:
        raise SystemExit("No ablation rows found in metrics.csv")

    min_viable = compute_min_viable_t_table(ablation)
    figures = {
        "fig_tm_grid_all12": build_tm_grid(trajectory),
        "fig_trajectory_aggregate": build_trajectory_aggregate(trajectory),
        "fig_ablation_aggregate": build_ablation_aggregate(ablation),
        "fig_min_viable_T_dotplot": build_min_viable_t_dotplot(min_viable),
        "fig_min_viable_T_cumulative": build_min_viable_t_cumulative(min_viable),
    }
    for stem, fig in figures.items():
        save_figure(fig, stem)


if __name__ == "__main__":
    main()
