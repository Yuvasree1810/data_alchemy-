"""
transform.py
------------
Data Transformation module for the Smart ETL Pipeline.

Responsibilities:
  1. Standardize column names and data types
  2. Handle missing values using configurable strategies
  3. Remove duplicate records
  4. Validate values against expected ranges
  5. Add audit columns (is_valid, flagged_reason, processed_at)
  6. Return a clean DataFrame + a separate report of all actions taken

Design principle:
  - NEVER silently drop data. Every decision (fill, flag, drop)
    is recorded in audit columns and logged.
  - Returns TWO DataFrames: clean data + transformation report.
    This is standard in production pipelines.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple
from utils import get_logger, load_config, timer

logger = get_logger(__name__)


class DataTransformer:
    """
    Transforms a raw DataFrame into a clean, validated DataFrame.

    Accepts any tabular DataFrame — not tied to weather data.
    Rules come entirely from config.yaml, making this reusable
    across different datasets and domains.
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Full config dict loaded from config.yaml
        """
        self.config          = config
        self.transform_cfg   = config.get("transform", {})
        self.required_cols   = self.transform_cfg.get("required_columns", [])
        self.valid_ranges    = self.transform_cfg.get("valid_ranges", {})
        self.fill_strategy   = self.transform_cfg.get("fill_strategy", {})

        # Tracks every action taken — becomes the transformation report
        self.audit_log = []

    # ──────────────────────────────────────────────────────────────
    # PUBLIC METHOD — called by main.py
    # ──────────────────────────────────────────────────────────────

    @timer
    def transform(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Master transformation method. Runs all steps in order.

        Args:
            df: Raw DataFrame from extract.py

        Returns:
            Tuple of:
              - clean_df   : Fully transformed DataFrame
              - report_df  : Audit report of every action taken
        """
        logger.info("=" * 55)
        logger.info("TRANSFORMATION PHASE STARTED")
        logger.info(f"Input shape: {df.shape}")
        logger.info("=" * 55)

        # Work on a copy — never mutate the original input
        df = df.copy()

        # ── Step 1: Standardize ──────────────────────────────────
        df = self._standardize_columns(df)

        # ── Step 2: Schema validation ────────────────────────────
        # Abort early if required columns are missing entirely
        valid, missing = self._validate_schema(df)
        if not valid:
            logger.error(
                f"Schema validation failed. Missing: {missing}. "
                f"Pipeline cannot continue."
            )
            raise ValueError(
                f"Required columns missing from data: {missing}"
            )

        # ── Step 3: Convert data types ───────────────────────────
        df = self._convert_dtypes(df)

        # ── Step 4: Remove duplicates ────────────────────────────
        df = self._remove_duplicates(df)

        # ── Step 5: Handle missing values ────────────────────────
        df = self._handle_missing_values(df)

        # ── Step 6: Validate value ranges ────────────────────────
        df = self._validate_ranges(df)

        # ── Step 7: Add audit columns ────────────────────────────
        df = self._add_audit_columns(df)

        # ── Build transformation report ──────────────────────────
        report_df = self._build_report()

        logger.info(f"Output shape: {df.shape}")
        logger.info(
            f"Valid rows  : {df['is_valid'].sum()} / {len(df)}"
        )
        logger.info("TRANSFORMATION PHASE COMPLETE")
        logger.info("=" * 55)

        return df, report_df

    # ──────────────────────────────────────────────────────────────
    # PRIVATE METHODS — one method per transformation step
    # ──────────────────────────────────────────────────────────────

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardizes column names to snake_case and strips whitespace
        from all string values.

        Why: Data from different APIs or teams uses inconsistent naming
        ('Temperature', 'TEMP', '  temp  '). Standardizing early means
        all downstream code uses consistent column names.
        """
        original_cols = list(df.columns)

        # Lowercase, strip spaces, replace spaces/hyphens with underscores
        df.columns = (
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ", "_", regex=False)
            .str.replace("-", "_", regex=False)
        )

        # Strip whitespace from all string cell values
        str_cols = df.select_dtypes(include="object").columns
        df[str_cols] = df[str_cols].apply(
            lambda col: col.str.strip() if col.dtype == "object" else col
        )

        renamed = {
            old: new
            for old, new in zip(original_cols, df.columns)
            if old != new
        }

        if renamed:
            logger.info(f"Columns renamed: {renamed}")
            self._log_action("standardize_columns", f"Renamed: {renamed}")
        else:
            logger.info("Column names already standardized")

        return df

    def _validate_schema(
        self, df: pd.DataFrame
    ) -> Tuple[bool, list]:
        """
        Checks that all required columns exist in the DataFrame.

        Returns:
            (True, [])           — all required columns present
            (False, [col, ...])  — list of missing column names
        """
        missing = [
            col for col in self.required_cols
            if col not in df.columns
        ]

        if missing:
            logger.error(f"Schema check FAILED — missing: {missing}")
            self._log_action("schema_validation", f"FAILED: {missing}")
            return False, missing

        logger.info(
            f"Schema check PASSED — all {len(self.required_cols)} "
            f"required columns present"
        )
        self._log_action("schema_validation", "PASSED")
        return True, []

    def _convert_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts columns to their correct data types.

        - 'timestamp' → datetime (critical for time-series queries)
        - numeric columns → float64 (handles any int/string mix)

        Why float64 and not int? Numeric columns may contain NaN
        values after missing value detection. Python int cannot hold
        NaN — float64 can. This is a common interview gotcha.
        """
        numeric_cols = [
            c for c in self.required_cols
            if c != "timestamp"
        ]

        # Convert timestamp
        if "timestamp" in df.columns:
            before = df["timestamp"].dtype
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], errors="coerce"
            )
            nat_count = df["timestamp"].isna().sum()
            logger.info(
                f"timestamp: {before} → datetime64 "
                f"({nat_count} unparseable values → NaT)"
            )
            self._log_action(
                "dtype_conversion",
                f"timestamp → datetime64, {nat_count} NaT values"
            )

        # Convert numeric columns
        converted = []
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                converted.append(col)

        logger.info(f"Numeric conversion applied to: {converted}")
        self._log_action(
            "dtype_conversion", f"Numeric cols converted: {converted}"
        )

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes fully duplicate rows.

        In time-series data, duplicate timestamps usually mean the
        same API response was processed twice (network retry bug).
        We keep the first occurrence.
        """
        before = len(df)

        # For time-series: treat duplicate timestamps as duplicates
        subset = ["timestamp"] if "timestamp" in df.columns else None
        df = df.drop_duplicates(subset=subset, keep="first")

        removed = before - len(df)

        if removed > 0:
            logger.warning(f"Removed {removed} duplicate rows")
            self._log_action(
                "remove_duplicates", f"Removed {removed} rows"
            )
        else:
            logger.info("No duplicates found")
            self._log_action("remove_duplicates", "No duplicates found")

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fills missing values using per-column strategies from config.

        Strategies:
          - mean         : fill with column average
          - median       : fill with column middle value
          - mode         : fill with most frequent value
          - forward_fill : carry last known value forward (good for
                           time-series — sensor dropout)
          - drop         : remove rows where this column is null

        Why not just drop all NaN rows? You lose good data.
        Why not just fill everything with mean? Mean is sensitive
        to outliers — median is safer for skewed distributions.
        Choosing the right strategy shows statistical maturity.
        """
        total_missing_before = df.isnull().sum().sum()
        logger.info(f"Total missing values before fill: {total_missing_before}")

        for col, strategy in self.fill_strategy.items():
            if col not in df.columns:
                continue

            missing_count = df[col].isnull().sum()
            if missing_count == 0:
                continue

            logger.info(
                f"Column '{col}': {missing_count} missing → "
                f"strategy='{strategy}'"
            )

            if strategy == "mean":
                fill_val = round(df[col].mean(), 4)
                df[col] = df[col].fillna(fill_val)
                self._log_action(
                    "missing_values",
                    f"{col}: filled {missing_count} NaN with "
                    f"mean={fill_val}"
                )

            elif strategy == "median":
                fill_val = round(df[col].median(), 4)
                df[col] = df[col].fillna(fill_val)
                self._log_action(
                    "missing_values",
                    f"{col}: filled {missing_count} NaN with "
                    f"median={fill_val}"
                )

            elif strategy == "mode":
                fill_val = df[col].mode()[0]
                df[col] = df[col].fillna(fill_val)
                self._log_action(
                    "missing_values",
                    f"{col}: filled {missing_count} NaN with "
                    f"mode={fill_val}"
                )

            elif strategy == "forward_fill":
                df[col] = df[col].ffill()
                self._log_action(
                    "missing_values",
                    f"{col}: forward-filled {missing_count} NaN values"
                )

            elif strategy == "drop":
                before = len(df)
                df = df.dropna(subset=[col])
                dropped = before - len(df)
                self._log_action(
                    "missing_values",
                    f"{col}: dropped {dropped} rows with NaN"
                )

        total_missing_after = df.isnull().sum().sum()
        logger.info(
            f"Total missing values after fill: {total_missing_after}"
        )

        return df

    def _validate_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validates each numeric column against min/max bounds from
        config.yaml.

        Rows outside valid ranges are NOT deleted — they are FLAGGED
        with is_valid=False and a reason string. This is critical:
        - Deleted data is gone forever
        - Flagged data can be reviewed, corrected, or quarantined
        - Auditors and analysts can investigate flagged records

        This approach is called 'soft validation' vs 'hard rejection'.
        """
        # Initialize flag columns
        df["is_valid"]       = True
        df["flagged_reason"] = ""

        for col, bounds in self.valid_ranges.items():
            if col not in df.columns:
                continue

            col_min = bounds.get("min")
            col_max = bounds.get("max")

            # Build mask of out-of-range rows
            mask = pd.Series(False, index=df.index)

            if col_min is not None:
                mask |= df[col] < col_min
            if col_max is not None:
                mask |= df[col] > col_max

            flagged_count = mask.sum()

            if flagged_count > 0:
                # Append reason to existing reason (may have multiple)
                reason = (
                    f"{col} out of range "
                    f"[{col_min}, {col_max}]"
                )
                df.loc[mask, "is_valid"] = False
                df.loc[mask, "flagged_reason"] = df.loc[
                    mask, "flagged_reason"
                ].apply(
                    lambda r: f"{r}; {reason}" if r else reason
                )

                logger.warning(
                    f"Column '{col}': {flagged_count} rows out of "
                    f"range [{col_min}, {col_max}]"
                )
                self._log_action(
                    "range_validation",
                    f"{col}: {flagged_count} rows flagged "
                    f"(outside [{col_min}, {col_max}])"
                )
            else:
                logger.info(f"Column '{col}': all values in valid range")

        total_flagged = (~df["is_valid"]).sum()
        logger.info(
            f"Range validation complete — "
            f"{total_flagged} rows flagged as invalid"
        )

        return df

    def _add_audit_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds metadata columns that every production pipeline should have.

        - processed_at : when this row was processed (UTC)
        - pipeline_version : version tag for tracking which code ran

        In production, these columns let you:
          - Reprocess only rows from a bad pipeline run
          - Compare data quality across pipeline versions
          - Answer 'when was this record last updated?'
        """
        df["processed_at"]     = datetime.utcnow()
        df["pipeline_version"] = "1.0.0"

        logger.info("Audit columns added: processed_at, pipeline_version")
        self._log_action(
            "audit_columns",
            "Added: processed_at, pipeline_version"
        )

        return df

    # ──────────────────────────────────────────────────────────────
    # AUDIT / REPORTING HELPERS
    # ──────────────────────────────────────────────────────────────

    def _log_action(self, step: str, detail: str):
        """Records every transformation action for the report."""
        self.audit_log.append({
            "step"      : step,
            "detail"    : detail,
            "timestamp" : datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        })

    def _build_report(self) -> pd.DataFrame:
        """
        Converts the audit log into a DataFrame — this becomes
        the transformation report saved alongside clean data.
        """
        return pd.DataFrame(self.audit_log)


# ─── Master function called by main.py ────────────────────────────

def run_transformation(
    raw_df: pd.DataFrame,
    config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Entry point for main.py.

    Args:
        raw_df  : Raw DataFrame from extract.py
        config  : Config dict from load_config()

    Returns:
        (clean_df, report_df)
    """
    transformer = DataTransformer(config)
    return transformer.transform(raw_df)


# ─── Quick self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    """
    Test transform.py in isolation.
    Run: python transform.py
    """
    from extract import run_extraction

    config = load_config()

    print("\n" + "="*55)
    print("  TESTING TRANSFORM.PY")
    print("="*55)

    # Step 1: Extract
    print("\n[1/3] Extracting data...")
    extracted = run_extraction(config)

    # Use CSV data (has planted anomalies — better for testing)
    raw_df = extracted.get("csv")

    if raw_df is None:
        print("Extraction failed. Check logs/pipeline.log")
        exit(1)

    print(f"Raw data shape  : {raw_df.shape}")
    print(f"Missing values  : {raw_df.isnull().sum().sum()}")
    print(f"\nRaw data preview:")
    print(raw_df.head(3).to_string())

    # Step 2: Transform
    print("\n[2/3] Transforming data...")
    clean_df, report_df = run_transformation(raw_df, config)

    # Step 3: Show results
    print("\n[3/3] Results:")
    print(f"\nClean data shape : {clean_df.shape}")
    print(f"Valid rows       : {clean_df['is_valid'].sum()}")
    print(f"Flagged rows     : {(~clean_df['is_valid']).sum()}")

    print("\n--- CLEAN DATA (first 5 rows) ---")
    print(clean_df.head().to_string())

    print("\n--- FLAGGED ROWS (invalid data) ---")
    flagged = clean_df[~clean_df["is_valid"]]
    if len(flagged) > 0:
        print(flagged[
            ["timestamp", "temperature_2m", "is_valid", "flagged_reason"]
        ].to_string())
    else:
        print("No flagged rows found")

    print("\n--- TRANSFORMATION REPORT ---")
    print(report_df.to_string())

    print("\n--- DATA TYPES ---")
    print(clean_df.dtypes)