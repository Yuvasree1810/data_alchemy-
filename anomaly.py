"""
anomaly.py
----------
Anomaly Detection module for the Smart ETL Pipeline.

Responsibilities:
  1. Detect statistical outliers using Z-score method
  2. Detect statistical outliers using IQR method
  3. Combine both methods (ensemble approach)
  4. Assign an anomaly score (0.0 = normal, 1.0 = definite anomaly)
  5. Return enriched DataFrame with anomaly labels

Why this is the AI component:
  Statistical anomaly detection is the foundation of unsupervised
  machine learning. Methods like Isolation Forest and Autoencoders
  (used at Netflix, Google) are extensions of these same principles.
  Starting here shows you understand the fundamentals before
  jumping to complex models.

Design principle:
  - Works on ANY numeric DataFrame — not just weather data
  - Thresholds are configurable via config.yaml
  - Every decision is explainable (shows WHICH column triggered the flag)
  - Produces an anomaly report alongside the enriched DataFrame
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, List
from utils import get_logger, load_config, timer

logger = get_logger(__name__)


class AnomalyDetector:
    """
    Detects anomalies in numeric columns using statistical methods.

    Supports:
      - Z-score  : distance from mean in standard deviations
      - IQR      : fence-based detection using quartiles
      - Ensemble : combines both for higher confidence flagging

    Can be extended later with:
      - Isolation Forest (sklearn)
      - Local Outlier Factor
      - Autoencoder-based detection
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Full config dict from config.yaml
        """
        anomaly_cfg = config.get("anomaly", {})

        self.z_threshold    = anomaly_cfg.get("z_score_threshold", 3.0)
        self.iqr_multiplier = anomaly_cfg.get("iqr_multiplier", 1.5)

        # Columns to skip during detection
        self.exclude_cols = {
            "timestamp", "source", "is_valid",
            "flagged_reason", "processed_at",
            "pipeline_version", "anomaly_score",
            "is_anomaly", "anomaly_reason"
        }

        # Stores per-column stats for the report
        self.detection_stats = []

    # ──────────────────────────────────────────────────────────────
    # PUBLIC METHOD
    # ──────────────────────────────────────────────────────────────

    @timer
    def detect(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Master detection method. Runs Z-score + IQR on all
        numeric columns, then combines results.

        Args:
            df: Clean DataFrame from transform.py

        Returns:
            Tuple of:
              - enriched_df  : Original df + anomaly columns added
              - report_df    : Per-column detection statistics
        """
        logger.info("=" * 55)
        logger.info("ANOMALY DETECTION PHASE STARTED")
        logger.info(f"Input shape: {df.shape}")
        logger.info("=" * 55)

        df = df.copy()

        # Identify numeric columns to analyze
        numeric_cols = self._get_numeric_columns(df)

        if not numeric_cols:
            logger.warning("No numeric columns found for anomaly detection")
            df = self._add_anomaly_columns(df, [], [])
            return df, pd.DataFrame()

        logger.info(f"Analyzing columns: {numeric_cols}")

        # ── Run both detection methods ───────────────────────────
        z_flags   = self._zscore_detection(df, numeric_cols)
        iqr_flags = self._iqr_detection(df, numeric_cols)

        # ── Combine results ──────────────────────────────────────
        df = self._combine_results(df, z_flags, iqr_flags, numeric_cols)

        # ── Build report ─────────────────────────────────────────
        report_df = pd.DataFrame(self.detection_stats)

        # ── Summary ──────────────────────────────────────────────
        total_anomalies = df["is_anomaly"].sum()
        anomaly_pct     = round(total_anomalies / len(df) * 100, 2)

        logger.info(f"Anomalies detected : {total_anomalies} / {len(df)} rows")
        logger.info(f"Anomaly rate       : {anomaly_pct}%")
        logger.info("ANOMALY DETECTION PHASE COMPLETE")
        logger.info("=" * 55)

        return df, report_df

    # ──────────────────────────────────────────────────────────────
    # DETECTION METHODS
    # ──────────────────────────────────────────────────────────────

    def _zscore_detection(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str]
    ) -> pd.DataFrame:
        """
        Z-score anomaly detection.

        For each numeric column:
          1. Calculate mean and standard deviation
          2. Compute Z-score for every value
          3. Flag rows where |Z| > threshold

        Returns:
            DataFrame of booleans — True means anomaly detected
            Shape: (len(df), len(numeric_cols))
        """
        logger.info(f"Running Z-score detection (threshold=±{self.z_threshold})")

        flags = pd.DataFrame(index=df.index)

        for col in numeric_cols:
            series  = df[col].dropna()
            mean    = series.mean()
            std     = series.std()

            if std == 0:
                # All values identical — no variance, skip
                logger.warning(
                    f"Column '{col}' has zero std dev — skipping Z-score"
                )
                flags[f"z_{col}"] = False
                continue

            # Calculate Z-score for entire column (including NaN rows)
            z_scores = (df[col] - mean) / std
            flagged  = z_scores.abs() > self.z_threshold

            flag_count = flagged.sum()
            logger.info(
                f"  Z-score | {col:30s} | "
                f"mean={mean:.2f} std={std:.2f} | "
                f"flagged={flag_count}"
            )

            flags[f"z_{col}"] = flagged

            self.detection_stats.append({
                "method"     : "Z-score",
                "column"     : col,
                "mean"       : round(mean, 4),
                "std"        : round(std, 4),
                "threshold"  : f"±{self.z_threshold}",
                "flagged"    : int(flag_count),
                "total_rows" : len(df)
            })

        return flags

    def _iqr_detection(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str]
    ) -> pd.DataFrame:
        """
        IQR (Interquartile Range) anomaly detection.

        For each numeric column:
          1. Calculate Q1, Q3, and IQR
          2. Compute lower and upper fences
          3. Flag rows outside the fences

        Returns:
            DataFrame of booleans — True means anomaly detected
        """
        logger.info(
            f"Running IQR detection (multiplier={self.iqr_multiplier})"
        )

        flags = pd.DataFrame(index=df.index)

        for col in numeric_cols:
            q1  = df[col].quantile(0.25)
            q3  = df[col].quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                logger.warning(
                    f"Column '{col}' has zero IQR — skipping IQR detection"
                )
                flags[f"iqr_{col}"] = False
                continue

            lower_fence = q1 - (self.iqr_multiplier * iqr)
            upper_fence = q3 + (self.iqr_multiplier * iqr)

            flagged    = (df[col] < lower_fence) | (df[col] > upper_fence)
            flag_count = flagged.sum()

            logger.info(
                f"  IQR     | {col:30s} | "
                f"Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} | "
                f"fences=[{lower_fence:.2f}, {upper_fence:.2f}] | "
                f"flagged={flag_count}"
            )

            flags[f"iqr_{col}"] = flagged

            self.detection_stats.append({
                "method"      : "IQR",
                "column"      : col,
                "Q1"          : round(q1, 4),
                "Q3"          : round(q3, 4),
                "IQR"         : round(iqr, 4),
                "lower_fence" : round(lower_fence, 4),
                "upper_fence" : round(upper_fence, 4),
                "flagged"     : int(flag_count),
                "total_rows"  : len(df)
            })

        return flags

    def _combine_results(
        self,
        df        : pd.DataFrame,
        z_flags   : pd.DataFrame,
        iqr_flags : pd.DataFrame,
        numeric_cols: List[str]
    ) -> pd.DataFrame:
        """
        Combines Z-score and IQR flags using ensemble logic.

        Anomaly score per row:
          - Each method that flags a column contributes 0.5 points
          - Score is normalized to [0.0, 1.0]
          - A row is marked is_anomaly=True if score > 0

        Anomaly reason:
          - Human-readable string showing exactly which column
            was flagged by which method
          - Example: "temperature_2m(Z+IQR); wind_speed_10m(IQR)"

        This explainability is what separates good ML systems
        from black boxes — critical for production use.
        """
        logger.info("Combining Z-score and IQR results...")

        # Initialize columns
        df["anomaly_score"]  = 0.0
        df["is_anomaly"]     = False
        df["anomaly_reason"] = ""

        total_signals = len(numeric_cols) * 2  # Z + IQR per column

        for col in numeric_cols:
            z_col   = f"z_{col}"
            iqr_col = f"iqr_{col}"

            z_flagged   = z_flags.get(z_col,   pd.Series(False, index=df.index))
            iqr_flagged = iqr_flags.get(iqr_col, pd.Series(False, index=df.index))

            # Add to score: each flag contributes equally
            df.loc[z_flagged,   "anomaly_score"] += 1
            df.loc[iqr_flagged, "anomaly_score"] += 1

            # Build reason string for each flagged row
            for idx in df.index:
                reasons = []
                if z_flagged.get(idx, False):
                    reasons.append("Z")
                if iqr_flagged.get(idx, False):
                    reasons.append("IQR")

                if reasons:
                    tag = f"{col}({'+'.join(reasons)})"
                    current = df.at[idx, "anomaly_reason"]
                    df.at[idx, "anomaly_reason"] = (
                        f"{current}; {tag}" if current else tag
                    )

        # Normalize score to [0.0, 1.0]
        if total_signals > 0:
            df["anomaly_score"] = (
                df["anomaly_score"] / total_signals
            ).round(4)

        # Mark as anomaly if any flag was raised
        df["is_anomaly"] = df["anomaly_score"] > 0

        logger.info(
            f"Ensemble complete — score range: "
            f"[{df['anomaly_score'].min():.3f}, "
            f"{df['anomaly_score'].max():.3f}]"
        )

        return df

    # ──────────────────────────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────────────────────────

    def _get_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Returns numeric columns eligible for anomaly detection.
        Excludes system/audit columns defined in self.exclude_cols.
        """
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        eligible = [c for c in numeric if c not in self.exclude_cols]
        return eligible

    def _add_anomaly_columns(
        self,
        df          : pd.DataFrame,
        z_flags_cols: list,
        iqr_flag_cols: list
    ) -> pd.DataFrame:
        """Adds empty anomaly columns when no numeric cols are found."""
        df["anomaly_score"]  = 0.0
        df["is_anomaly"]     = False
        df["anomaly_reason"] = ""
        return df

    def get_summary(self, df: pd.DataFrame) -> dict:
        """
        Returns a summary dictionary of anomaly detection results.
        Used by report.py and the Streamlit frontend.

        Returns:
            dict with total rows, anomaly count, rate, and top anomalies
        """
        if "is_anomaly" not in df.columns:
            return {}

        anomalies    = df[df["is_anomaly"] == True]
        total        = len(df)
        total_anom   = len(anomalies)

        return {
            "total_rows"      : total,
            "total_anomalies" : total_anom,
            "anomaly_rate_pct": round(total_anom / total * 100, 2),
            "clean_rows"      : total - total_anom,
            "top_anomalies"   : (
                anomalies
                .sort_values("anomaly_score", ascending=False)
                .head(5)[["timestamp", "anomaly_score", "anomaly_reason"]]
                .to_dict("records")
            ) if total_anom > 0 else []
        }


# ─── Master function called by main.py ────────────────────────────

def run_anomaly_detection(
    df: pd.DataFrame,
    config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Entry point for main.py.

    Args:
        df     : Clean DataFrame from transform.py
        config : Config dict from load_config()

    Returns:
        (enriched_df, anomaly_report_df)
    """
    detector = AnomalyDetector(config)
    return detector.detect(df)


# ─── Quick self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    """
    Test anomaly.py in isolation.
    Run: python anomaly.py
    """
    from extract import run_extraction
    from transform import run_transformation

    config = load_config()

    print("\n" + "="*55)
    print("  TESTING ANOMALY.PY")
    print("="*55)

    # Step 1: Extract
    print("\n[1/3] Extracting raw data...")
    extracted = run_extraction(config)
    raw_df    = extracted.get("csv")

    if raw_df is None:
        print("Extraction failed. Check logs/pipeline.log")
        exit(1)

    # Step 2: Transform
    print("[2/3] Transforming data...")
    clean_df, _ = run_transformation(raw_df, config)

    # Step 3: Detect anomalies
    print("[3/3] Running anomaly detection...")
    enriched_df, report_df = run_anomaly_detection(clean_df, config)

    # ── Results ──────────────────────────────────────────────────
    print("\n--- ANOMALY DETECTION RESULTS ---")
    print(f"Total rows    : {len(enriched_df)}")
    print(f"Anomalies     : {enriched_df['is_anomaly'].sum()}")
    print(
        f"Anomaly rate  : "
        f"{enriched_df['is_anomaly'].mean()*100:.1f}%"
    )

    print("\n--- ANOMALOUS ROWS ---")
    anomalies = enriched_df[enriched_df["is_anomaly"] == True]

    if len(anomalies) > 0:
        print(
            anomalies[[
                "timestamp",
                "temperature_2m",
                "anomaly_score",
                "anomaly_reason"
            ]].to_string()
        )
    else:
        print("No anomalies detected")

    print("\n--- DETECTION STATISTICS REPORT ---")
    if not report_df.empty:
        print(report_df.to_string())

    print("\n--- ANOMALY SCORE DISTRIBUTION ---")
    print(enriched_df["anomaly_score"].value_counts().sort_index())

    # Summary
    detector = AnomalyDetector(config)
    summary  = detector.get_summary(enriched_df)
    print("\n--- SUMMARY ---")
    for key, val in summary.items():
        if key != "top_anomalies":
            print(f"  {key:25s}: {val}")

    print("\n  Top anomalies:")
    for row in summary.get("top_anomalies", []):
        print(f"    → {row}")