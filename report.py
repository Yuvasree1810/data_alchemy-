"""
report.py
---------
Report Generation module for the Smart ETL Pipeline.

Responsibilities:
  1. Collect outputs from all pipeline stages
  2. Generate automated insights (rule-based intelligence)
  3. Compute column-level statistics
  4. Render a professional HTML report using Jinja2
  5. Optionally export to PDF using WeasyPrint

Design principle:
  - Report is the FINAL deliverable — what a manager or analyst sees
  - Insights are auto-generated (no manual writing needed)
  - Template-based rendering separates logic from presentation
  - Works even if DB load failed — uses in-memory DataFrames
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional
from jinja2 import Environment, FileSystemLoader
from utils import get_logger, timer

logger = get_logger(__name__)


class ReportGenerator:
    """
    Generates a professional HTML (and optional PDF) report
    summarizing the entire ETL pipeline run.

    Uses Jinja2 templating — the same engine used by Flask
    and Django. Shows you understand web templating patterns.
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load Jinja2 environment pointing to templates folder
        self.jinja_env = Environment(
            loader=FileSystemLoader("templates")
        )

    # ──────────────────────────────────────────────────────────────
    # PUBLIC METHOD
    # ──────────────────────────────────────────────────────────────

    @timer
    def generate(
        self,
        enriched_df    : pd.DataFrame,
        transform_report: pd.DataFrame,
        chart_paths    : dict,
        load_results   : dict,
        config         : dict,
        data_source    : str = "CSV + API"
    ) -> dict:
        """
        Master report generation method.

        Args:
            enriched_df     : Final DataFrame after all pipeline stages
            transform_report: Audit log from transform.py
            chart_paths     : Dict of chart name → file path
            load_results    : Dict of load outcomes from load.py
            config          : Full config dict
            data_source     : Label for the data source

        Returns:
            dict with html_path and pdf_path
        """
        logger.info("=" * 55)
        logger.info("REPORT GENERATION STARTED")
        logger.info("=" * 55)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── Build all template data ──────────────────────────────
        summary      = self._build_summary(enriched_df)
        insights     = self._generate_insights(enriched_df, summary)
        col_stats    = self._build_column_stats(enriched_df)
        anomalous    = self._get_anomalous_rows(enriched_df)
        chart_list   = self._prepare_chart_list(chart_paths)
        transform_log = (
            transform_report.to_dict("records")
            if not transform_report.empty else []
        )

        # Get display columns for anomaly table
        display_cols = self._get_display_columns(enriched_df)

        # ── Render HTML ──────────────────────────────────────────
        template = self.jinja_env.get_template("report_template.html")

        html_content = template.render(
            generated_at     = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            pipeline_version = "1.0.0",
            data_source      = data_source,
            summary          = summary,
            insights         = insights,
            col_stats        = col_stats,
            anomalous_rows   = anomalous,
            anomaly_cols     = display_cols,
            transform_report = transform_log,
            charts           = chart_list,
            load_results     = load_results
        )

        # ── Save HTML ────────────────────────────────────────────
        html_path = self.output_dir / f"report_{timestamp}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"HTML report saved: {html_path}")

        # ── Save PDF (optional) ──────────────────────────────────
        pdf_path = self._export_pdf(html_content, timestamp)

        results = {
            "html_path": str(html_path),
            "pdf_path" : pdf_path
        }

        logger.info("REPORT GENERATION COMPLETE")
        logger.info("=" * 55)

        return results

    # ──────────────────────────────────────────────────────────────
    # DATA BUILDERS
    # ──────────────────────────────────────────────────────────────

    def _build_summary(self, df: pd.DataFrame) -> dict:
        """
        Builds the top-level metric card data.
        These numbers appear as the big cards at the top of the report.
        """
        total         = len(df)
        anomalies     = int(df["is_anomaly"].sum()) \
                        if "is_anomaly" in df.columns else 0
        invalid       = int((~df["is_valid"]).sum()) \
                        if "is_valid" in df.columns else 0
        clean         = total - max(anomalies, invalid)
        missing_filled = int(df.isnull().sum().sum())

        return {
            "total_rows"      : total,
            "clean_rows"      : max(clean, 0),
            "total_anomalies" : anomalies,
            "invalid_rows"    : invalid,
            "anomaly_rate_pct": round(anomalies / total * 100, 2)
                                if total > 0 else 0,
            "missing_filled"  : missing_filled
        }

    def _generate_insights(
        self,
        df     : pd.DataFrame,
        summary: dict
    ) -> list:
        """
        Automatically generates human-readable insights.

        This is rule-based intelligence — analyzing the data and
        producing plain-English observations. In production, this
        could be powered by an LLM for natural language generation.

        Each insight has:
          - level   : info | warning | danger | success
          - icon    : emoji for visual scanning
          - message : plain English explanation
        """
        insights = []
        rate = summary["anomaly_rate_pct"]

        # ── Anomaly rate insight ─────────────────────────────────
        if rate == 0:
            insights.append({
                "level"  : "success",
                "icon"   : "✅",
                "message": (
                    f"Data quality is excellent — no anomalies detected "
                    f"across all {summary['total_rows']} records."
                )
            })
        elif rate < 5:
            insights.append({
                "level"  : "warning",
                "icon"   : "⚠️",
                "message": (
                    f"Low anomaly rate detected: {rate}% "
                    f"({summary['total_anomalies']} of "
                    f"{summary['total_rows']} rows). "
                    f"Review quarantine table for details."
                )
            })
        else:
            insights.append({
                "level"  : "danger",
                "icon"   : "🚨",
                "message": (
                    f"High anomaly rate: {rate}% of records flagged. "
                    f"Investigate data source quality — possible sensor "
                    f"malfunction or data pipeline issue upstream."
                )
            })

        # ── Per-column insights ───────────────────────────────────
        numeric_cols = df.select_dtypes(include=np.number).columns
        exclude      = {
            "anomaly_score", "is_valid", "is_anomaly",
            "pipeline_version"
        }

        for col in numeric_cols:
            if col in exclude:
                continue

            col_data = df[col].dropna()
            if col_data.empty:
                continue

            mean = col_data.mean()
            std  = col_data.std()
            cv   = (std / mean * 100) if mean != 0 else 0

            # High variability insight
            if cv > 50:
                insights.append({
                    "level"  : "warning",
                    "icon"   : "📊",
                    "message": (
                        f"Column '{col}' shows high variability "
                        f"(coefficient of variation = {cv:.1f}%). "
                        f"This may indicate inconsistent sensor readings "
                        f"or mixed data sources."
                    )
                })

            # Skewness insight
            skew = float(col_data.skew())
            if abs(skew) > 1:
                direction = "right (positive)" if skew > 0 else "left (negative)"
                insights.append({
                    "level"  : "info",
                    "icon"   : "📈",
                    "message": (
                        f"Column '{col}' is skewed {direction} "
                        f"(skewness={skew:.2f}). "
                        f"Consider log transformation before using "
                        f"this feature in ML models."
                    )
                })

        # ── Missing data insight ──────────────────────────────────
        missing_total = df.isnull().sum().sum()
        if missing_total > 0:
            insights.append({
                "level"  : "info",
                "icon"   : "🔧",
                "message": (
                    f"{missing_total} missing values were automatically "
                    f"filled using configured fill strategies "
                    f"(mean/median/forward-fill). "
                    f"Original values are logged in the transformation report."
                )
            })
        else:
            insights.append({
                "level"  : "success",
                "icon"   : "✅",
                "message": "No missing values found in the dataset."
            })

        # ── Load insight ──────────────────────────────────────────
        insights.append({
            "level"  : "info",
            "icon"   : "💾",
            "message": (
                f"{summary['clean_rows']} clean records saved to output. "
                f"{summary['total_anomalies']} anomalous records "
                f"quarantined for review."
            )
        })

        return insights

    def _build_column_stats(self, df: pd.DataFrame) -> list:
        """
        Builds per-column statistics for the report table.
        """
        exclude = {
            "anomaly_score", "is_valid", "is_anomaly",
            "pipeline_version"
        }
        numeric_cols = [
            c for c in df.select_dtypes(include=np.number).columns
            if c not in exclude
        ]

        rows = []
        for col in numeric_cols:
            anom_count = 0
            if "is_anomaly" in df.columns:
                anom_count = int(
                    df.loc[df["is_anomaly"] == True, col].notna().sum()
                )

            rows.append({
                "column"   : col,
                "mean"     : f"{df[col].mean():.3f}",
                "std"      : f"{df[col].std():.3f}",
                "min"      : f"{df[col].min():.3f}",
                "max"      : f"{df[col].max():.3f}",
                "missing"  : int(df[col].isna().sum()),
                "anomalies": anom_count
            })

        return rows

    def _get_anomalous_rows(self, df: pd.DataFrame) -> list:
        """Returns anomalous rows as a list of dicts for the template."""
        if "is_anomaly" not in df.columns:
            return []

        anom_df = df[df["is_anomaly"] == True].copy()

        if anom_df.empty:
            return []

        # Round floats for clean display
        for col in anom_df.select_dtypes(include=np.number).columns:
            anom_df[col] = anom_df[col].round(4)

        return anom_df.head(20).to_dict("records")

    def _get_display_columns(self, df: pd.DataFrame) -> list:
        """Returns the main data columns (excludes audit cols)."""
        exclude = {
            "source", "is_valid", "flagged_reason",
            "processed_at", "pipeline_version",
            "anomaly_score", "is_anomaly", "anomaly_reason"
        }
        return [c for c in df.columns if c not in exclude][:5]

    def _prepare_chart_list(self, chart_paths: dict) -> list:
        """
        Prepares chart data for the Jinja2 template.
        Only includes PNG charts (not HTML interactive charts).
        Converts paths to absolute so HTML report can find images.
        """
        title_map = {
            "time_series"   : "Time Series with Anomaly Overlay",
            "heatmap"       : "Correlation Heatmap",
            "distributions" : "Feature Distributions",
            "summary_table" : "Summary Statistics Table",
            "anomaly_scores": "Anomaly Score Distribution"
        }

        charts = []
        for name, path in chart_paths.items():
            if not path or not path.endswith(".png"):
                continue
            if not Path(path).exists():
                continue

            abs_path = Path(path).resolve()
            charts.append({
                "title": title_map.get(name, name),
                "path" : str(abs_path)
            })

        return charts

    def _export_pdf(
        self, html_content: str, timestamp: str
    ) -> str:
        """
        Exports HTML report to PDF using WeasyPrint.
        Gracefully skips if WeasyPrint is not installed.

        Returns:
            str: PDF path if successful, empty string otherwise
        """
        try:
            from weasyprint import HTML
            pdf_path = self.output_dir / f"report_{timestamp}.pdf"
            HTML(string=html_content).write_pdf(str(pdf_path))
            logger.info(f"PDF report saved: {pdf_path}")
            return str(pdf_path)

        except ImportError:
            logger.warning(
                "WeasyPrint not installed — skipping PDF export. "
                "HTML report is fully functional."
            )
            return ""

        except Exception as e:
            logger.warning(f"PDF export failed: {e}")
            return ""


# ─── Master function called by main.py ────────────────────────────

def run_report(
    enriched_df     : pd.DataFrame,
    transform_report: pd.DataFrame,
    chart_paths     : dict,
    load_results    : dict,
    config          : dict,
    data_source     : str = "CSV + API"
) -> dict:
    """Entry point for main.py."""
    generator = ReportGenerator()
    return generator.generate(
        enriched_df,
        transform_report,
        chart_paths,
        load_results,
        config,
        data_source
    )