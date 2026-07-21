# 🌦️ Bangladesh Weather Analysis

Exploratory data analysis and a rainfall prediction model built on 9 years (2015–2023) of daily weather data across 8 divisions of Bangladesh (Dhaka, Chittagong, Rajshahi, Khulna, Sylhet, Barisal, Rangpur, Mymensingh).

> **Note on data:** `data/bd_weather.csv` in this repo is a *simulated* dataset built to mirror real Bangladesh climate patterns (monsoon rainfall June–Sept, pre-monsoon heat, cool dry winters), so the pipeline can be run and reviewed end-to-end without a download. See [Using Real Data](#using-real-data) below to swap in actual observations — the rest of the code works unchanged.

## 📊 Key Findings

- Rainfall is heavily concentrated in the June–September monsoon, with the rest of the year comparatively dry.
- Sylhet division records the highest rainfall totals; Rajshahi and Rangpur (northwest) are the driest.
- National average temperature shows a mild upward trend across the 2015–2023 window.
- Humidity and rainfall are positively correlated; wind speed picks up during the pre-monsoon (nor'wester) season.
- A linear regression using temperature, humidity, wind speed, month, and division explains a modest share of daily rainfall variance (R² ≈ 0.2) — daily rainfall is noisy, and this is called out honestly in the writeup rather than overclaiming.

## 🖼️ Visualizations

| Monthly Rainfall vs Temperature | Rainfall by Division |
|---|---|
| ![monthly](images/monthly_rain_temp.png) | ![division](images/rainfall_by_division.png) |

| Yearly Temperature Trend | Correlation Heatmap |
|---|---|
| ![yearly](images/yearly_temp_trend.png) | ![corr](images/correlation_heatmap.png) |

## 🧰 Tech Stack

- **Python**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Modeling**: scikit-learn (Linear Regression)
- **Environment**: Jupyter Notebook

## 📁 Project Structure

```
bd-weather-analysis/
├── data/
│   └── bd_weather.csv          # daily weather data (date, division, temp_c, rainfall_mm, humidity_pct, wind_kmh)
├── notebooks/
│   └── bd_weather_analysis.ipynb   # main notebook (EDA + modeling, same as src/ scripts)
├── src/
│   ├── generate_data.py        # builds the simulated dataset
│   └── analysis.py             # EDA, charts, and the prediction model
├── images/                     # saved chart outputs
├── requirements.txt
└── README.md
```

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/bd-weather-analysis.git
cd bd-weather-analysis
pip install -r requirements.txt

# (optional) regenerate the simulated dataset
python src/generate_data.py

# run the full EDA + model pipeline, saves charts to images/
python src/analysis.py

# or explore interactively
jupyter notebook notebooks/bd_weather_analysis.ipynb
```

## 🌐 Using Real Data

To replace the simulated data with real observations, keep the same columns (`date, division, temp_c, rainfall_mm, humidity_pct, wind_kmh`) and pull from:

1. **NASA POWER API** (free, no signup) — https://power.larc.nasa.gov/data-access-viewer/
2. **Kaggle** — search "Bangladesh Weather Dataset"
3. **Bangladesh Meteorological Department** — https://bmd.gov.bd (official source, may require a request)

## 🔮 Possible Extensions

- Time-series forecasting (ARIMA / Prophet) instead of a static regression
- Flood-risk early-warning model using rainfall + river data
- Streamlit dashboard for interactive exploration by division/year

## 📄 License

MIT — free to use and adapt.
