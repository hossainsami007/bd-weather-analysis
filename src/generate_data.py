
import numpy as np
import pandas as pd

np.random.seed(42)

DIVISIONS = {
    # division: (base_temp_c, rain_intensity_factor, humidity_base)
    "Dhaka":      (26.5, 1.00, 75),
    "Chittagong": (26.0, 1.25, 80),
    "Rajshahi":   (26.8, 0.75, 68),
    "Khulna":     (26.3, 1.05, 78),
    "Sylhet":     (24.5, 1.6,  82),
    "Barisal":    (26.4, 1.15, 79),
    "Rangpur":    (25.5, 0.85, 72),
    "Mymensingh": (25.8, 1.10, 76),
}

date_range = pd.date_range("2015-01-01", "2023-12-31", freq="D")

rows = []
for div, (base_temp, rain_factor, hum_base) in DIVISIONS.items():
    for date in date_range:
        doy = date.dayofyear
        month = date.month

        # Seasonal temperature curve (peak ~April-May, dip ~Jan)
        seasonal_temp = base_temp + 8 * np.sin((doy - 60) / 365 * 2 * np.pi)
        temp = seasonal_temp + np.random.normal(0, 1.5)

        # Monsoon rainfall: heavy June-Sept, light otherwise
        if month in [6, 7, 8, 9]:
            rain_prob = 0.75
            rain_mean = 18 * rain_factor
        elif month in [4, 5, 10]:
            rain_prob = 0.35
            rain_mean = 8 * rain_factor
        else:
            rain_prob = 0.08
            rain_mean = 2 * rain_factor

        rainfall = max(0, np.random.exponential(rain_mean)) if np.random.rand() < rain_prob else 0.0

        # Humidity correlates with rainfall season
        humidity = np.clip(hum_base + (10 if month in [6,7,8,9] else -5) + np.random.normal(0, 4), 30, 100)

        # Wind speed (km/h) - higher pre-monsoon (nor'westers) and monsoon
        wind = np.clip(np.random.normal(10 if month in [3,4,5,6,7,8] else 6, 3), 0, None)

        rows.append([date, div, round(temp, 1), round(rainfall, 1), round(humidity, 1), round(wind, 1)])

df = pd.DataFrame(rows, columns=["date", "division", "temp_c", "rainfall_mm", "humidity_pct", "wind_kmh"])
df.to_csv("/home/claude/bd-weather-analysis/data/bd_weather.csv", index=False)
print(f"Generated {len(df):,} rows -> data/bd_weather.csv")
print(df.head())
