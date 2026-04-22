"""Run once to generate data.csv with 10,000 rows of synthetic OHLCV data."""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 10000
close = 100 + np.cumsum(np.random.randn(n) * 0.5)
open_ = close + np.random.randn(n) * 0.3
high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 0.2)
low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 0.2)
volume = np.random.randint(1000, 10000, size=n)

df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})
df.to_csv("data.csv", index=False)
print(f"data.csv created with {len(df)} rows")
