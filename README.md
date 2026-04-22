# MLOps Batch Signal Job

A minimal MLOps-style batch pipeline that computes a rolling-mean trading signal on OHLCV data.

## Project Structure

```
mlops-task/
├── run.py            # Main batch job
├── config.yaml       # Job configuration
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Docker build definition
├── metrics.json      # Sample output (success run)
└── run.log           # Sample log (success run)
```

## Local Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate data.csv (first time only)
```bash
python generate_data.py
```

### 3. Run the job
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build & Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The Docker build runs the job during image build. The container prints the final `metrics.json` to stdout on run.

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4990,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

## Config Fields

| Field   | Type   | Description                        |
|---------|--------|------------------------------------|
| seed    | int    | Random seed for reproducibility    |
| window  | int    | Rolling mean window size           |
| version | string | Pipeline version tag               |

## Signal Logic

- Compute rolling mean on `close` with the configured `window`
- First `window - 1` rows produce NaN and are excluded from signal computation
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over all valid rows
