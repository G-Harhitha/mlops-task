import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def write_metrics(output_path: str, payload: dict):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Invalid config structure")
    required = {"seed", "window", "version"}
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")
    if not isinstance(cfg["seed"], int):
        raise ValueError("Config 'seed' must be an integer")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config 'window' must be a positive integer")
    return cfg


def load_data(input_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {input_path}")
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")
    if df.empty:
        raise ValueError("Input CSV is empty")
    if "close" not in df.columns:
        raise ValueError("Input CSV missing required column: 'close'")
    return df


def run(input_path: str, config_path: str, output_path: str, log_file: str):
    logger = setup_logging(log_file)
    start_time = time.time()
    version = "unknown"

    try:
        logger.info("Job started")

        # 1. Load + validate config
        cfg = load_config(config_path)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]
        logger.info(f"Config loaded and validated — version={version}, seed={seed}, window={window}")

        np.random.seed(seed)

        # 2. Load + validate dataset
        df = load_data(input_path)
        logger.info(f"Rows loaded: {len(df)}")

        # 3. Rolling mean — first (window-1) rows produce NaN and are excluded from signal
        df["rolling_mean"] = df["close"].rolling(window=window).mean()
        logger.info(f"Rolling mean computed with window={window}; first {window - 1} rows excluded from signal")

        # 4. Signal: 1 if close > rolling_mean, else 0 (only on valid rows)
        valid = df["rolling_mean"].notna()
        df.loc[valid, "signal"] = (df.loc[valid, "close"] > df.loc[valid, "rolling_mean"]).astype(int)
        logger.info("Signal generated: 1 if close > rolling_mean, else 0")

        # 5. Metrics
        rows_processed = len(df)
        signal_rate = round(float(df.loc[valid, "signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(output_path, metrics)
        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}")
        logger.info("Job completed successfully")

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.error(f"Job failed: {e}")
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(e),
        }
        write_metrics(output_path, error_payload)
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    run(args.input, args.config, args.output, args.log_file)
