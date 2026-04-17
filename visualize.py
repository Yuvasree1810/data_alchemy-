"""
visualize.py
------------
Visualization module for the Smart ETL Pipeline.

Responsibilities:
  1. Time series plot of all numeric columns
  2. Anomaly overlay — highlight detected anomalies on the chart
  3. Correlation heatmap — relationships between variables
  4. Distribution plots — histogram + KDE per column
  5. Anomaly score distribution — shows confidence spread
  6. Save all charts to charts/ folder

Design principle:
  - Every function saves its chart AND returns the file path
  - Streamlit frontend imports these paths to display charts
  - Charts are generated even without a database connection
  - Uses both Matplotlib (static) and Plotly (interactive)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import List, Optional
from utils import get_logger, timer

logger = get_logger(__name__)

# ── Global chart style ────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi"       : 120,
    "figure.facecolor" : "white",
    "axes.titlesize"   : 13,
    "axes.labelsize"   : 11,
    "xtick.labelsize"  : 9,
    "ytick.labelsize"  : 9,
})

CHARTS_DIR = Path("charts")


class PipelineVisualizer:
    """
    Generates all visualizations for the ETL pipeline.

    Accepts any DataFrame — not tied to weather data.
    Automatically detects numeric columns to visualize.
    """

    def __init__(self, output_dir: str = "charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.generated_charts = []   # tracks all saved file paths

    # ──────────────────────────────────────────────────────────────
    # CHART 1 — Time Series with Anomaly Overlay
    # ──────────────────────────────────────────────────────────────

    @timer
    def plot_time_series(self, df: pd.DataFrame) -> str:
        """
        Plots all numeric columns over time.
        Anomalous points are overlaid as red markers.

        This is the most important chart — shows data quality
        issues visually at a glance.
        """
        numeric_cols = self._get_plottable_columns(df)

        if not numeric_cols:
            logger.warning("No numeric columns to plot")
            return ""

        time_col = self._get_time_column(df)
        n_cols   = len(numeric_cols)

        fig, axes = plt.subplots(
            n_cols, 1,
            figsize=(14, 4 * n_cols),
            sharex=True
        )

        # Handle single column case
        if n_cols == 1:
            axes = [axes]

        for ax, col in zip(axes, numeric_cols):
            x = df[time_col] if time_col else df.index

            # Main line
            ax.plot(
                x, df[col],
                color="#4C72B0", linewidth=1.5,
                label=col, zorder=2
            )

            # Anomaly overlay
            if "is_anomaly" in df.columns:
                anom = df[df["is_anomaly"] == True]
                if not anom.empty:
                    ax.scatter(
                        anom[time_col] if time_col else anom.index,
                        anom[col],
                        color="red", s=80, zorder=5,
                        label="Anomaly", marker="X"
                    )

            # Range validation flags
            if "is_valid" in df.columns:
                invalid = df[df["is_valid"] == False]
                if not invalid.empty:
                    ax.scatter(
                        invalid[time_col] if time_col else invalid.index,
                        invalid[col],
                        color="orange", s=60, zorder=4,
                        label="Out of range", marker="^",
                        alpha=0.8
                    )

            ax.set_ylabel(col, fontsize=10)
            ax.set_title(f"{col} over time", pad=8)
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(True, alpha=0.4)

            # Format datetime x-axis
            if time_col and pd.api.types.is_datetime64_any_dtype(df[time_col]):
                ax.xaxis.set_major_formatter(
                    mdates.DateFormatter("%m-%d %H:%M")
                )
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

        plt.suptitle(
            "Time Series — All Metrics with Anomaly Overlay",
            fontsize=14, fontweight="bold", y=1.01
        )
        plt.tight_layout()

        path = self.output_dir / "time_series.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()

        logger.info(f"Chart saved: {path}")
        self.generated_charts.append(str(path))
        return str(path)

    # ──────────────────────────────────────────────────────────────
    # CHART 2 — Correlation Heatmap
    # ──────────────────────────────────────────────────────────────

    @timer
    def plot_correlation_heatmap(self, df: pd.DataFrame) -> str:
        """
        Correlation heatmap of all numeric columns.

        Why this matters:
          High correlation between variables can indicate:
          - Redundant features (both carry same information)
          - Multicollinearity (problem for regression models)
          - Physical relationships worth investigating
        """
        numeric_cols = self._get_plottable_columns(df)

        if len(numeric_cols) < 2:
            logger.warning("Need at least 2 numeric columns for heatmap")
            return ""

        corr_matrix = df[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 7))

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(
            corr_matrix,
            mask    = mask,
            annot   = True,
            fmt     = ".2f",
            cmap    = "coolwarm",
            center  = 0,
            vmin    = -1, vmax = 1,
            square  = True,
            ax      = ax,
            linewidths = 0.5,
            cbar_kws = {"shrink": 0.8}
        )

        ax.set_title(
            "Correlation Heatmap — Numeric Features",
            fontsize=13, pad=15
        )
        plt.tight_layout()

        path = self.output_dir / "correlation_heatmap.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()

        logger.info(f"Chart saved: {path}")
        self.generated_charts.append(str(path))
        return str(path)

    # ──────────────────────────────────────────────────────────────
    # CHART 3 — Distribution Plots
    # ──────────────────────────────────────────────────────────────

    @timer
    def plot_distributions(self, df: pd.DataFrame) -> str:
        """
        Histogram + KDE (Kernel Density Estimate) for each
        numeric column. Anomalous values shown in red.

        KDE shows the underlying probability distribution —
        useful for checking if data is normally distributed
        (which affects which anomaly detection methods to use).
        """
        numeric_cols = self._get_plottable_columns(df)

        if not numeric_cols:
            return ""

        n     = len(numeric_cols)
        ncols = 2
        nrows = (n + 1) // 2

        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(14, 4 * nrows)
        )
        axes = axes.flatten() if n > 1 else [axes]

        for i, col in enumerate(numeric_cols):
            ax = axes[i]

            clean_vals = df[col].dropna()

            # Main distribution
            ax.hist(
                clean_vals,
                bins=20, color="#4C72B0",
                alpha=0.6, edgecolor="white",
                label="All values", density=True
            )

            # KDE overlay
            try:
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(clean_vals)
                x   = np.linspace(clean_vals.min(), clean_vals.max(), 200)
                ax.plot(x, kde(x), color="#4C72B0", linewidth=2)
            except Exception:
                pass  # skip KDE if scipy unavailable

            # Highlight anomaly values
            if "is_anomaly" in df.columns:
                anom_vals = df.loc[
                    df["is_anomaly"] == True, col
                ].dropna()
                if not anom_vals.empty:
                    for val in anom_vals:
                        ax.axvline(
                            val, color="red",
                            linewidth=2, linestyle="--",
                            label=f"Anomaly: {val:.2f}"
                        )

            ax.set_title(f"Distribution — {col}", pad=8)
            ax.set_xlabel(col)
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        # Hide empty subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(
            "Feature Distributions with Anomaly Markers",
            fontsize=14, fontweight="bold"
        )
        plt.tight_layout()

        path = self.output_dir / "distributions.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()

        logger.info(f"Chart saved: {path}")
        self.generated_charts.append(str(path))
        return str(path)

    # ──────────────────────────────────────────────────────────────
    # CHART 4 — Anomaly Score Chart (Interactive Plotly)
    # ──────────────────────────────────────────────────────────────

    @timer
    def plot_anomaly_scores(self, df: pd.DataFrame) -> str:
        """
        Interactive Plotly bar chart of anomaly scores per row.

        Plotly produces HTML — the Streamlit frontend can
        render this as a fully interactive chart (hover, zoom, pan).

        Color scale:
          Green (0.0) → Yellow (0.5) → Red (1.0)
        """
        if "anomaly_score" not in df.columns:
            logger.warning("No anomaly_score column found")
            return ""

        time_col = self._get_time_column(df)
        x_vals   = (
            df[time_col].astype(str)
            if time_col else df.index.astype(str)
        )

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x    = x_vals,
            y    = df["anomaly_score"],
            marker_color = df["anomaly_score"],
            marker_colorscale = [
                [0.0, "#2ecc71"],
                [0.5, "#f39c12"],
                [1.0, "#e74c3c"]
            ],
            marker_showscale = True,
            marker_colorbar  = dict(title="Score"),
            text  = df.get("anomaly_reason", ""),
            hovertemplate = (
                "<b>%{x}</b><br>"
                "Score: %{y:.3f}<br>"
                "Reason: %{text}<extra></extra>"
            )
        ))

        fig.update_layout(
            title     = "Anomaly Score per Record",
            xaxis_title = "Timestamp",
            yaxis_title = "Anomaly Score (0=clean, 1=anomaly)",
            yaxis     = dict(range=[0, 1.1]),
            height    = 450,
            plot_bgcolor = "white",
            paper_bgcolor = "white",
            font      = dict(size=12),
            hovermode = "x unified"
        )

        path = self.output_dir / "anomaly_scores.html"
        fig.write_html(str(path))

        # Also save as static PNG for reports
        try:
            png_path = self.output_dir / "anomaly_scores.png"
            fig.write_image(str(png_path))
            self.generated_charts.append(str(png_path))
        except Exception:
            logger.warning("Could not save PNG — kaleido may not be installed")

        logger.info(f"Interactive chart saved: {path}")
        self.generated_charts.append(str(path))
        return str(path)

    # ──────────────────────────────────────────────────────────────
    # CHART 5 — Summary Statistics Table
    # ──────────────────────────────────────────────────────────────

    @timer
    def plot_summary_table(self, df: pd.DataFrame) -> str:
        """
        Generates a clean summary statistics table as a PNG.
        Includes mean, std, min, max, missing count, anomaly count.
        """
        numeric_cols = self._get_plottable_columns(df)

        if not numeric_cols:
            return ""

        rows = []
        for col in numeric_cols:
            anom_count = 0
            if "is_anomaly" in df.columns:
                anom_count = int(
                    df.loc[df["is_anomaly"] == True, col]
                    .notna().sum()
                )
            rows.append({
                "Column"   : col,
                "Mean"     : f"{df[col].mean():.2f}",
                "Std"      : f"{df[col].std():.2f}",
                "Min"      : f"{df[col].min():.2f}",
                "Max"      : f"{df[col].max():.2f}",
                "Missing"  : int(df[col].isna().sum()),
                "Anomalies": anom_count
            })

        stats_df = pd.DataFrame(rows)

        fig, ax = plt.subplots(
            figsize=(12, max(3, len(rows) * 0.7 + 1.5))
        )
        ax.axis("off")

        table = ax.table(
            cellText    = stats_df.values,
            colLabels   = stats_df.columns,
            cellLoc     = "center",
            loc         = "center",
        )

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)

        # Style header row
        for j in range(len(stats_df.columns)):
            table[0, j].set_facecolor("#2C3E50")
            table[0, j].set_text_props(color="white", fontweight="bold")

        # Alternate row colors
        for i in range(1, len(rows) + 1):
            color = "#EBF5FB" if i % 2 == 0 else "white"
            for j in range(len(stats_df.columns)):
                table[i, j].set_facecolor(color)

        ax.set_title(
            "Pipeline Summary Statistics",
            fontsize=13, fontweight="bold", pad=20
        )

        path = self.output_dir / "summary_table.png"
        plt.savefig(path, bbox_inches="tight", dpi=120)
        plt.close()

        logger.info(f"Chart saved: {path}")
        self.generated_charts.append(str(path))
        return str(path)

    # ──────────────────────────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────────────────────────

    def _get_plottable_columns(self, df: pd.DataFrame) -> List[str]:
        """Returns numeric columns eligible for visualization."""
        exclude = {
            "anomaly_score", "is_valid", "is_anomaly",
            "pipeline_version"
        }
        numeric = df.select_dtypes(include=[np.number]).columns
        return [c for c in numeric if c not in exclude]

    def _get_time_column(
        self, df: pd.DataFrame
    ) -> Optional[str]:
        """Finds the timestamp/datetime column if present."""
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
            if "time" in col.lower() or "date" in col.lower():
                return col
        return None

    def get_all_chart_paths(self) -> list:
        """Returns paths of all generated charts."""
        return self.generated_charts


# ─── Master function called by main.py ────────────────────────────

def run_visualization(
    df    : pd.DataFrame,
    config: dict
) -> dict:
    """
    Entry point for main.py and Streamlit frontend.

    Runs all 5 visualizations and returns their file paths.

    Returns:
        dict mapping chart name → file path
    """
    logger.info("=" * 55)
    logger.info("VISUALIZATION PHASE STARTED")
    logger.info("=" * 55)

    viz = PipelineVisualizer()

    paths = {
        "time_series"  : viz.plot_time_series(df),
        "heatmap"      : viz.plot_correlation_heatmap(df),
        "distributions": viz.plot_distributions(df),
        "anomaly_scores": viz.plot_anomaly_scores(df),
        "summary_table": viz.plot_summary_table(df)
    }

    generated = [p for p in paths.values() if p]
    logger.info(f"Generated {len(generated)} charts → charts/ folder")
    logger.info("VISUALIZATION PHASE COMPLETE")
    logger.info("=" * 55)

    return paths


# ─── Quick self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    from extract import run_extraction
    from transform import run_transformation
    from anomaly import run_anomaly_detection
    from utils import load_config          # ← this line was missing

    config = load_config()

    print("\n" + "="*55)
    print("  TESTING VISUALIZE.PY")
    print("="*55)

    print("\n[1/4] Extracting...")
    extracted   = run_extraction(config)
    raw_df      = extracted.get("csv")

    print("[2/4] Transforming...")
    clean_df, _ = run_transformation(raw_df, config)

    print("[3/4] Detecting anomalies...")
    enriched_df, _ = run_anomaly_detection(clean_df, config)

    print("[4/4] Generating visualizations...")
    chart_paths = run_visualization(enriched_df, config)

    print("\n--- GENERATED CHARTS ---")
    for name, path in chart_paths.items():
        status = "✓" if path else "✗"
        print(f"  {status} {name:20s} → {path}")

    print("\nOpen the charts/ folder in VS Code to preview images!")