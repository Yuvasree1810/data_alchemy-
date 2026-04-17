"""
extract.py
----------
Data Extraction module for the Smart ETL Pipeline.

Responsibilities:
  - Fetch live weather data from the Open-Meteo REST API
  - Read historical weather data from a local CSV file
  - Return clean pandas DataFrames to the caller (main.py)
  - Handle network errors, timeouts, and bad responses gracefully

Design principle:
  This module only EXTRACTS — it does NOT clean or transform.
  Raw data goes out exactly as received. Transformation is
  handled separately in transform.py.
"""

import requests
import pandas as pd
from typing import Optional
from utils import get_logger, load_config, timer

# Each module gets its own named logger
logger = get_logger(__name__)


class APIExtractor:
    """
    Handles all data extraction from REST APIs.

    Using a class here (instead of plain functions) lets us:
      - Store configuration as instance attributes
      - Easily swap the API URL for different environments
      - Add retry logic and session management cleanly

    In interviews: mention this is the Strategy Pattern —
    you can swap extractors without changing the pipeline.
    """

    def __init__(self, config: dict):
        """
        Initialize with the full config dictionary.

        Args:
            config: Loaded from config/config.yaml via load_config()
        """
        self.base_url = config["api"]["base_url"]
        self.params   = config["api"]["params"]
        self.timeout  = 30  # seconds before giving up on a request

    @timer
    def fetch(self) -> Optional[pd.DataFrame]:
        """
        Fetches weather forecast data from the Open-Meteo API.

        Flow:
          1. Send GET request with parameters
          2. Validate HTTP response
          3. Parse JSON → extract the 'hourly' block
          4. Convert to DataFrame
          5. Return DataFrame or None on failure

        Returns:
            pd.DataFrame with columns:
                timestamp, temperature_2m,
                relative_humidity_2m, wind_speed_10m
            None if the request fails for any reason.
        """
        logger.info(f"Connecting to API: {self.base_url}")
        logger.debug(f"Request parameters: {self.params}")

        try:
            response = requests.get(
                self.base_url,
                params=self.params,
                timeout=self.timeout
            )

            # Raises HTTPError for 4xx and 5xx status codes
            # Without this check, a 404 or 500 would silently
            # return an empty/error response instead of raising
            response.raise_for_status()

            logger.info(
                f"API responded: HTTP {response.status_code} "
                f"in {response.elapsed.total_seconds():.2f}s"
            )

            return self._parse_response(response.json())

        except requests.exceptions.ConnectionError:
            logger.error("Network error — check your internet connection")
            return None

        except requests.exceptions.Timeout:
            logger.error(f"Request timed out after {self.timeout}s")
            return None

        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error from API: {e}")
            return None

        except requests.exceptions.RequestException as e:
            # Catch-all for any other requests-related error
            logger.error(f"Unexpected request error: {e}")
            return None

    def _parse_response(self, data: dict) -> Optional[pd.DataFrame]:
        """
        Parses the raw JSON response from Open-Meteo into a DataFrame.

        Open-Meteo returns data in this structure:
        {
          "hourly": {
            "time": ["2024-01-01T00:00", ...],
            "temperature_2m": [28.5, ...],
            "relative_humidity_2m": [72, ...],
            "wind_speed_10m": [12.3, ...]
          }
        }

        We extract the 'hourly' block and convert it directly.

        Args:
            data: Parsed JSON dictionary from the API

        Returns:
            pd.DataFrame or None if parsing fails
        """
        try:
            hourly = data.get("hourly")

            if not hourly:
                logger.error("API response missing 'hourly' key")
                logger.debug(f"Full response keys: {list(data.keys())}")
                return None

            df = pd.DataFrame({
                "timestamp"             : hourly["time"],
                "temperature_2m"        : hourly["temperature_2m"],
                "relative_humidity_2m"  : hourly["relative_humidity_2m"],
                "wind_speed_10m"        : hourly["wind_speed_10m"],
            })

            # Mark source so downstream modules know where this came from
            df["source"] = "api"

            logger.info(
                f"API extraction successful — "
                f"{len(df)} rows, {len(df.columns)} columns"
            )
            logger.debug(f"Columns: {list(df.columns)}")

            return df

        except KeyError as e:
            logger.error(f"Expected key missing in API response: {e}")
            return None

        except Exception as e:
            logger.error(f"Failed to parse API response: {e}")
            return None


class CSVExtractor:
    """
    Handles all data extraction from local CSV files.

    Keeping CSV and API extraction in separate classes means
    you can add a new source (e.g. DatabaseExtractor, S3Extractor)
    without touching existing code — Open/Closed Principle.
    """

    def __init__(self, file_path: str):
        """
        Args:
            file_path: Path to the CSV file to read
        """
        self.file_path = file_path

    @timer
    def fetch(self) -> Optional[pd.DataFrame]:
        """
        Reads a CSV file and returns it as a DataFrame.

        Includes:
          - File existence check (clear error message)
          - Empty file detection
          - Schema validation (expected columns present)

        Returns:
            pd.DataFrame or None on failure
        """
        logger.info(f"Reading CSV file: '{self.file_path}'")

        # Define what columns we expect — validate after loading
        expected_columns = {
            "timestamp",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m"
        }

        try:
            df = pd.read_csv(self.file_path)

            # Check file isn't empty
            if df.empty:
                logger.warning(f"CSV file is empty: '{self.file_path}'")
                return None

            # Check all expected columns are present
            missing_cols = expected_columns - set(df.columns)
            if missing_cols:
                logger.error(
                    f"CSV missing required columns: {missing_cols}"
                )
                return None

            # Mark data source
            df["source"] = "csv"

            logger.info(
                f"CSV extraction successful — "
                f"{len(df)} rows, {len(df.columns)} columns"
            )

            # Log a preview for debugging
            logger.debug(f"First row:\n{df.iloc[0].to_dict()}")

            return df

        except FileNotFoundError:
            logger.error(f"CSV file not found: '{self.file_path}'")
            return None

        except pd.errors.EmptyDataError:
            logger.error(f"CSV file has no data: '{self.file_path}'")
            return None

        except pd.errors.ParserError as e:
            logger.error(f"CSV parsing failed — malformed file: {e}")
            return None

        except Exception as e:
            logger.error(f"Unexpected error reading CSV: {e}")
            return None


def run_extraction(config: dict) -> dict[str, Optional[pd.DataFrame]]:
    """
    Master extraction function — called by main.py.

    Runs both extractors and returns their results in a dictionary.
    main.py decides what to do if one of them returns None.

    Args:
        config: Full config dictionary from load_config()

    Returns:
        {
            "api": DataFrame or None,
            "csv": DataFrame or None
        }
    """
    logger.info("=" * 55)
    logger.info("EXTRACTION PHASE STARTED")
    logger.info("=" * 55)

    results = {}

    # --- API Extraction ---
    api_extractor = APIExtractor(config)
    results["api"] = api_extractor.fetch()

    # --- CSV Extraction ---
    csv_path = "data/sample_data.csv"
    csv_extractor = CSVExtractor(csv_path)
    results["csv"] = csv_extractor.fetch()

    # --- Summary ---
    api_status = "SUCCESS" if results["api"] is not None else "FAILED"
    csv_status = "SUCCESS" if results["csv"] is not None else "FAILED"

    logger.info(f"Extraction summary → API: {api_status} | CSV: {csv_status}")
    logger.info("=" * 55)

    return results


# ─── Quick self-test ───────────────────────────────────────────────
if __name__ == "__main__":
    """
    Run this file directly to test extraction in isolation:
        python extract.py
    """
    config = load_config()

    print("\n" + "="*55)
    print("  TESTING EXTRACT.PY")
    print("="*55)

    results = run_extraction(config)

    # --- Show API result ---
    print("\n--- API DATA (first 5 rows) ---")
    if results["api"] is not None:
        print(results["api"].head())
        print(f"Shape: {results['api'].shape}")
    else:
        print("API extraction failed. Check logs/pipeline.log")

    # --- Show CSV result ---
    print("\n--- CSV DATA (first 5 rows) ---")
    if results["csv"] is not None:
        print(results["csv"].head())
        print(f"Shape: {results['csv'].shape}")
        print("\n--- FULL CSV (to see planted anomalies) ---")
        print(results["csv"].to_string())
    else:
        print("CSV extraction failed. Check logs/pipeline.log")