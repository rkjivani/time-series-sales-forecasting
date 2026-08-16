"""
generate_data.py
-----------------
Generates a synthetic monthly retail sales dataset for this time-series forecasting project.
Built with a genuine trend + yearly seasonality + noise, so there's a real underlying pattern
for the SARIMA model to learn and forecast — not pure random noise.

Run: python generate_data.py
Output: monthly_sales.csv (in this folder)
"""

import numpy as np
import pandas as pd

np.random.seed(5)

N_MONTHS = 60  # 5 years of monthly history
dates = pd.date_range("2021-01-01", periods=N_MONTHS, freq="MS")

t = np.arange(N_MONTHS)

# gentle upward trend
trend = 42000 + 380 * t

# yearly seasonality: Nov/Dec holiday peak, summer dip, back-to-school bump in Sep
month_seasonality = {
    1: -0.10, 2: -0.08, 3: -0.02, 4: 0.00, 5: 0.02, 6: -0.05,
    7: -0.07, 8: 0.00, 9: 0.06, 10: 0.05, 11: 0.22, 12: 0.35,
}
seasonal = np.array([trend[i] * month_seasonality[dates[i].month] for i in range(N_MONTHS)])

# small amount of autocorrelated noise (random walk component) + white noise
noise = np.zeros(N_MONTHS)
for i in range(1, N_MONTHS):
    noise[i] = 0.4 * noise[i - 1] + np.random.normal(0, 900)

white_noise = np.random.normal(0, 700, N_MONTHS)

sales = trend + seasonal + noise + white_noise
sales = np.round(np.clip(sales, 5000, None), 2)

df = pd.DataFrame({"month": dates, "sales": sales})
df.to_csv("monthly_sales.csv", index=False)

print(df.tail(12))
print(f"\nGenerated {len(df)} months of data, {dates[0].date()} to {dates[-1].date()}")
