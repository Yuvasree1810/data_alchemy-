"""
main.py
-------
Pipeline Orchestrator for the Smart ETL Pipeline.

This is the single entry point for the entire pipeline.
It calls each module in order, passes outputs between them,
handles failures gracefully, and produces a final report.

Run the full pipeline:
    python main.py

Design principle:
  - main.py has NO business logic — it only orchestrates
  - Each stage is wrapped in try/except — one failure doesn't
    kill the entire pipeline
  - Pipeline state is tracked in a results dict
  - Execution time of each stage is logged
"""

import sys
import time
from datetime import datetime
from utils import get_logger, load_config, timer

logger = get_logger("main")


def print_banner():
    """Prints a startup banner — professional touch."""
    banner = """
╔══════════════════════════════════════════════════════╗
║       AI-Powered Smart ETL Pipeline  v1.0.0         ║
║       Built with Python | Pandas | SQLAlchemy        ║
║       Anomaly Detection: Z-score + IQR Ensemble      ║
╚══════════════════════════════════════════════════════╝
    """
    print(banner)


def print_stage(stage_num: int, name: str):
    """Prints a clear stage separator."""
    print(f"\n{'─'*55}")
    print(f"  STAGE {stage_num}: {name}")
    print(f"{'─'*55}")


def print_summary(pipeline_results: dict, total_time: float):
    """Prints the final pipeline execution summary."""
    print(f"\n{'═'*55}")
    print("  PIPELINE EXECUTION SUMMARY")
    print(f"{'═'*55}")

    stages = [
        ("Extract",   pipeline_results.get("extract_ok")),
        ("Transform", pipeline_results.get("transform_ok")),
        ("Anomaly",   pipeline_results.get("anomaly_ok")),
        ("Load",      pipeline_results.get("load_ok")),
        ("Visualize", pipeline_results.get("visualize_ok")),
        ("Report",    pipeline_results.get("report_ok")),
    ]

    for name, status in stages:
        icon = "✓" if status else "✗"
        print(f"  {icon}  {name}")

    print(f"\n  Total execution time : {total_time:.2f}s")

    if pipeline_results.get("html_report"):
        print(f"  HTML report          : {pipeline_results['html_report']}")
    if pipeline_results.get("csv_output"):
        print(f"  CSV output           : {pipeline_results['csv_output']}")

    print(f"{'═'*55}\n")


@timer
def run_pipeline(source: str = "csv") -> dict:
    """
    Executes the full ETL pipeline end to end.

    Args:
        source: 'csv', 'api', or 'both'
                Determines which extracted data flows through
                the rest of the pipeline.

    Returns:
        dict: Full pipeline results including paths and statuses
    """
    pipeline_results = {}
    start_time       = time.perf_counter()

    print_banner()
    logger.info(f"Pipeline started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Data source selected: {source}")

    # ══════════════════════════════════════════════════════════
    # STAGE 1 — EXTRACT
    # ══════════════════════════════════════════════════════════
    print_stage(1, "EXTRACT")

    try:
        from extract import run_extraction
        config = load_config()

        extracted = run_extraction(config)

        # Select which data to use downstream
        if source == "api":
            raw_df = extracted.get("api")
            src_label = "API"
        elif source == "csv":
            raw_df = extracted.get("csv")
            src_label = "CSV"
        else:
            # Combine both sources
            api_df = extracted.get("api")
            csv_df = extracted.get("csv")

            import pandas as pd
            frames = [f for f in [api_df, csv_df] if f is not None]
            raw_df    = pd.concat(frames, ignore_index=True) if frames else None
            src_label = "CSV + API"

        if raw_df is None:
            logger.error("Extraction returned no data — aborting pipeline")
            pipeline_results["extract_ok"] = False
            return pipeline_results

        logger.info(f"Extracted {len(raw_df)} rows from {src_label}")
        pipeline_results["extract_ok"] = True
        pipeline_results["raw_rows"]   = len(raw_df)

    except Exception as e:
        logger.error(f"STAGE 1 FAILED: {e}")
        pipeline_results["extract_ok"] = False
        return pipeline_results

    # ══════════════════════════════════════════════════════════
    # STAGE 2 — TRANSFORM
    # ══════════════════════════════════════════════════════════
    print_stage(2, "TRANSFORM")

    try:
        from transform import run_transformation

        clean_df, transform_report = run_transformation(raw_df, config)

        logger.info(
            f"Transformation complete — "
            f"{len(clean_df)} rows, "
            f"{clean_df['is_valid'].sum()} valid"
        )
        pipeline_results["transform_ok"]      = True
        pipeline_results["clean_rows"]        = len(clean_df)
        pipeline_results["valid_rows"]        = int(clean_df["is_valid"].sum())
        pipeline_results["transform_report"]  = transform_report

    except Exception as e:
        logger.error(f"STAGE 2 FAILED: {e}")
        pipeline_results["transform_ok"] = False
        return pipeline_results

    # ══════════════════════════════════════════════════════════
    # STAGE 3 — ANOMALY DETECTION
    # ══════════════════════════════════════════════════════════
    print_stage(3, "ANOMALY DETECTION")

    try:
        from anomaly import run_anomaly_detection

        enriched_df, anomaly_report = run_anomaly_detection(clean_df, config)

        anomaly_count = int(enriched_df["is_anomaly"].sum())
        anomaly_rate  = round(anomaly_count / len(enriched_df) * 100, 2)

        logger.info(
            f"Anomalies detected: {anomaly_count} "
            f"({anomaly_rate}%)"
        )
        pipeline_results["anomaly_ok"]    = True
        pipeline_results["anomaly_count"] = anomaly_count
        pipeline_results["anomaly_rate"]  = anomaly_rate
        pipeline_results["enriched_df"]   = enriched_df

    except Exception as e:
        logger.error(f"STAGE 3 FAILED: {e}")
        pipeline_results["anomaly_ok"] = False
        enriched_df = clean_df  # continue with clean data
        pipeline_results["enriched_df"] = enriched_df

    # ══════════════════════════════════════════════════════════
    # STAGE 4 — LOAD
    # ══════════════════════════════════════════════════════════
    print_stage(4, "LOAD")

    try:
        from load import run_load

        load_results = run_load(enriched_df, config)

        pipeline_results["load_ok"]    = True
        pipeline_results["csv_output"] = load_results.get("csv_path", "")
        pipeline_results["load_results"] = load_results

        logger.info(
            f"Load complete — "
            f"CSV: {load_results.get('csv_path', 'N/A')}"
        )

    except Exception as e:
        logger.error(f"STAGE 4 FAILED: {e}")
        pipeline_results["load_ok"]      = False
        pipeline_results["load_results"] = {}

    # ══════════════════════════════════════════════════════════
    # STAGE 5 — VISUALIZE
    # ══════════════════════════════════════════════════════════
    print_stage(5, "VISUALIZE")

    try:
        from visualize import run_visualization

        chart_paths = run_visualization(enriched_df, config)

        generated = sum(1 for p in chart_paths.values() if p)
        logger.info(f"Generated {generated} charts → charts/ folder")

        pipeline_results["visualize_ok"] = True
        pipeline_results["chart_paths"]  = chart_paths

    except Exception as e:
        logger.error(f"STAGE 5 FAILED: {e}")
        pipeline_results["visualize_ok"] = False
        pipeline_results["chart_paths"]  = {}

    # ══════════════════════════════════════════════════════════
    # STAGE 6 — REPORT
    # ══════════════════════════════════════════════════════════
    print_stage(6, "REPORT")

    try:
        from report import run_report

        report_results = run_report(
            enriched_df      = enriched_df,
            transform_report = pipeline_results.get(
                "transform_report",
                __import__("pandas").DataFrame()
            ),
            chart_paths  = pipeline_results.get("chart_paths", {}),
            load_results = pipeline_results.get("load_results", {}),
            config       = config,
            data_source  = src_label
        )

        pipeline_results["report_ok"]    = True
        pipeline_results["html_report"]  = report_results.get("html_path", "")
        pipeline_results["pdf_report"]   = report_results.get("pdf_path", "")

        logger.info(
            f"Report saved: {report_results.get('html_path', '')}"
        )

    except Exception as e:
        logger.error(f"STAGE 6 FAILED: {e}")
        pipeline_results["report_ok"] = False

    # ══════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════
    total_time = time.perf_counter() - start_time
    print_summary(pipeline_results, total_time)

    logger.info(
        f"Pipeline completed in {total_time:.2f}s"
    )

    return pipeline_results


# ─── Entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    """
    Run the full pipeline:
        python main.py          ← uses CSV source (default)
        python main.py api      ← uses API source
        python main.py both     ← combines CSV + API
    """
    source = sys.argv[1] if len(sys.argv) > 1 else "csv"

    valid_sources = ["csv", "api", "both"]
    if source not in valid_sources:
        print(f"Invalid source '{source}'. Choose from: {valid_sources}")
        sys.exit(1)

    results = run_pipeline(source=source)

    # Exit with error code if critical stages failed
    if not results.get("extract_ok") or not results.get("transform_ok"):
        sys.exit(1)