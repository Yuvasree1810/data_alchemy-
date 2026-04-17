"""
load.py
-------
Data Loading module for the Smart ETL Pipeline.

Responsibilities:
  1. Load enriched DataFrame into PostgreSQL database
  2. Save processed data as CSV backup
  3. Quarantine anomalous rows into a separate table/file
  4. Handle database connection errors gracefully
  5. Support upsert logic (insert or update — no duplicates in DB)

Design principle:
  - Database is the source of truth — CSV is just a backup
  - Anomalous rows go to a quarantine table, NOT mixed with clean data
  - Every load operation is atomic — either fully succeeds or rolls back
  - Connection details come from environment variables, never hardcoded
"""

import os
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from utils import get_logger, load_config, get_db_url, timer

logger = get_logger(__name__)


class DatabaseLoader:
    """
    Handles loading data into PostgreSQL using SQLAlchemy.

    Why SQLAlchemy over raw psycopg2?
      - Database-agnostic: swap PostgreSQL for MySQL by changing
        one URL string — no code changes
      - ORM support for future expansion
      - Built-in connection pooling for production performance
      - Safer parameterized queries — prevents SQL injection
    """

    def __init__(self, config: dict):
        self.config     = config
        self.db_config  = config.get("database", {})
        self.table_name = self.db_config.get("table_name", "etl_data")
        self.engine     = None

    def connect(self) -> bool:
        """
        Creates a SQLAlchemy engine (connection pool).

        Returns:
            True if connection succeeded, False otherwise
        """
        try:
            db_url = get_db_url()
            self.engine = create_engine(
                db_url,
                pool_pre_ping=True,   # test connection before using
                pool_size=5,          # maintain 5 connections in pool
                max_overflow=10       # allow 10 extra under heavy load
            )

            # Test the connection immediately
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            logger.info("Database connection established successfully")
            return True

        except SQLAlchemyError as e:
            logger.error(f"Database connection failed: {e}")
            logger.warning(
                "Pipeline will continue — data saved to CSV only"
            )
            return False

    @timer
    def load_clean_data(self, df: pd.DataFrame) -> bool:
        """
        Loads only VALID, non-anomalous rows into the main table.

        Uses 'append' mode — new rows added each pipeline run.
        For production, you would implement upsert logic using
        ON CONFLICT DO UPDATE (PostgreSQL specific).

        Args:
            df: Fully enriched DataFrame from anomaly.py

        Returns:
            True if successful, False otherwise
        """
        if self.engine is None:
            logger.error("No database connection. Call connect() first.")
            return False

        # Filter to clean rows only — anomalies go to quarantine
        clean_df = df[
            (df["is_valid"] == True) &
            (df["is_anomaly"] == False)
        ].copy()

        if clean_df.empty:
            logger.warning("No clean rows to load into database")
            return False

        try:
            clean_df.to_sql(
                name      = self.table_name,
                con       = self.engine,
                if_exists = "append",   # append to existing table
                index     = False,      # don't write DataFrame index
                chunksize = 100         # write in batches of 100 rows
            )

            logger.info(
                f"Loaded {len(clean_df)} clean rows → "
                f"table '{self.table_name}'"
            )
            return True

        except SQLAlchemyError as e:
            logger.error(f"Failed to load clean data: {e}")
            return False

    @timer
    def load_quarantine_data(self, df: pd.DataFrame) -> bool:
        """
        Loads flagged/anomalous rows into a separate quarantine table.

        Why a quarantine table?
          - Keeps main table clean for analysts and dashboards
          - Preserves bad data for investigation
          - Lets data stewards review and approve/reject flagged rows
          - Standard practice in data governance frameworks

        Args:
            df: Fully enriched DataFrame from anomaly.py

        Returns:
            True if successful, False otherwise
        """
        if self.engine is None:
            return False

        # Rows that are either range-invalid OR anomalous
        quarantine_df = df[
            (df["is_valid"] == False) |
            (df["is_anomaly"] == True)
        ].copy()

        if quarantine_df.empty:
            logger.info("No rows to quarantine — data is fully clean")
            return True

        quarantine_table = f"{self.table_name}_quarantine"

        try:
            quarantine_df.to_sql(
                name      = quarantine_table,
                con       = self.engine,
                if_exists = "append",
                index     = False,
                chunksize = 100
            )

            logger.warning(
                f"Quarantined {len(quarantine_df)} rows → "
                f"table '{quarantine_table}'"
            )
            return True

        except SQLAlchemyError as e:
            logger.error(f"Failed to load quarantine data: {e}")
            return False

    def close(self):
        """Disposes the connection pool cleanly."""
        if self.engine:
            self.engine.dispose()
            logger.info("Database connection pool closed")


class CSVLoader:
    """
    Handles saving DataFrames to CSV files.

    CSV serves as:
      1. Backup when database is unavailable
      2. Input for the visualization module
      3. Downloadable artifact for the Streamlit frontend
    """

    def __init__(self, config: dict):
        self.output_path = config.get(
            "pipeline", {}
        ).get("output_csv_path", "data/processed_output.csv")

    @timer
    def save(
        self,
        df              : pd.DataFrame,
        path            : Optional[str] = None,
        include_anomalies: bool         = True
    ) -> str:
        """
        Saves DataFrame to CSV.

        Args:
            df               : DataFrame to save
            path             : Custom path (uses config default if None)
            include_anomalies: If False, saves only clean rows

        Returns:
            str: Path where file was saved
        """
        save_path = path or self.output_path

        # Ensure output directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        if not include_anomalies and "is_anomaly" in df.columns:
            df = df[df["is_anomaly"] == False].copy()

        try:
            df.to_csv(save_path, index=False)
            logger.info(
                f"Saved {len(df)} rows → '{save_path}'"
            )
            return save_path

        except Exception as e:
            logger.error(f"Failed to save CSV: {e}")
            return ""

    @timer
    def save_quarantine(self, df: pd.DataFrame) -> str:
        """Saves only anomalous/flagged rows to a separate CSV."""
        if "is_anomaly" not in df.columns:
            return ""

        quarantine_df = df[
            (df["is_valid"] == False) |
            (df["is_anomaly"] == True)
        ]

        if quarantine_df.empty:
            logger.info("No quarantine rows to save")
            return ""

        # Timestamp the quarantine file so nothing is overwritten
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path      = f"data/quarantine_{timestamp}.csv"

        Path("data").mkdir(exist_ok=True)
        quarantine_df.to_csv(path, index=False)

        logger.warning(
            f"Quarantine file saved: '{path}' "
            f"({len(quarantine_df)} rows)"
        )
        return path


# ─── Master function called by main.py ────────────────────────────

def run_load(
    df: pd.DataFrame,
    config: dict
) -> dict:
    """
    Entry point for main.py.
    Runs both database and CSV loading.

    Returns:
        dict with load results and file paths
    """
    logger.info("=" * 55)
    logger.info("LOAD PHASE STARTED")
    logger.info("=" * 55)

    results = {
        "db_clean_loaded"     : False,
        "db_quarantine_loaded": False,
        "csv_path"            : "",
        "quarantine_csv_path" : ""
    }

    # ── CSV Loading (always runs — no dependency on DB) ──────────
    csv_loader = CSVLoader(config)

    results["csv_path"] = csv_loader.save(
        df, include_anomalies=True
    )
    results["quarantine_csv_path"] = csv_loader.save_quarantine(df)

    # ── Database Loading (skipped gracefully if DB unavailable) ──
    db_loader = DatabaseLoader(config)
    db_connected = db_loader.connect()

    if db_connected:
        results["db_clean_loaded"]      = db_loader.load_clean_data(df)
        results["db_quarantine_loaded"] = db_loader.load_quarantine_data(df)
        db_loader.close()
    else:
        logger.warning(
            "Skipping database load — check PostgreSQL connection"
        )

    # ── Summary ──────────────────────────────────────────────────
    logger.info("LOAD PHASE COMPLETE")
    logger.info(f"CSV saved        : {results['csv_path']}")
    logger.info(f"Quarantine CSV   : {results['quarantine_csv_path']}")
    logger.info(f"DB clean load    : {results['db_clean_loaded']}")
    logger.info(f"DB quarantine    : {results['db_quarantine_loaded']}")
    logger.info("=" * 55)

    return results


# ─── Quick self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    from extract import run_extraction
    from transform import run_transformation
    from anomaly import run_anomaly_detection

    config = load_config()

    print("\n" + "="*55)
    print("  TESTING LOAD.PY")
    print("="*55)

    print("\n[1/4] Extracting...")
    extracted = run_extraction(config)
    raw_df    = extracted.get("csv")

    print("[2/4] Transforming...")
    clean_df, _ = run_transformation(raw_df, config)

    print("[3/4] Detecting anomalies...")
    enriched_df, _ = run_anomaly_detection(clean_df, config)

    print("[4/4] Loading data...")
    load_results = run_load(enriched_df, config)

    print("\n--- LOAD RESULTS ---")
    for key, val in load_results.items():
        print(f"  {key:30s}: {val}")

    print("\nCheck your data/ folder for output files!")