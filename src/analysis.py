
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

sns.set_style("whitegrid")
IMG_DIR = "images"

# ---------- 1. Load & clean ----------
df = pd.read_csv("data/bd_weather.csv", parse_dates=["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.month_name()

print("=== Dataset Overview ===")
print(f"Rows: {len(df):,} | Divisions: {df['division'].nunique()} | Date range: {df.date.min().date()} to {df.date.max().date()}")
print("\nMissing values:\n", df.isna().sum())
print("\nSummary stats:\n", df[["temp_c", "rainfall_mm", "humidity_pct", "wind_kmh"]].describe().round(2))

# ---------- 2. National monthly averages ----------
monthly = df.groupby(["month", "month_name"]).agg(
    avg_temp=("temp_c", "mean"),
    total_rain=("rainfall_mm", "sum"),
    avg_humidity=("humidity_pct", "mean"),
).reset_index().sort_values("month")

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()
ax1.bar(monthly["month_name"], monthly["total_rain"], color="#4C72B0", alpha=0.6, label="Total Rainfall (mm)")
ax2.plot(monthly["month_name"], monthly["avg_temp"], color="#C44E52", marker="o", linewidth=2, label="Avg Temp (°C)")
ax1.set_ylabel("Total Rainfall (mm)")
ax2.set_ylabel("Avg Temperature (°C)")
ax1.set_title("Bangladesh: Monthly Rainfall vs Temperature (2015-2023, all divisions)")
plt.xticks(rotation=45)
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/monthly_rain_temp.png", dpi=150)
plt.close(fig)

# ---------- 3. Division comparison ----------
div_stats = df.groupby("division").agg(
    avg_temp=("temp_c", "mean"),
    total_rain=("rainfall_mm", "sum"),
).reset_index().sort_values("total_rain", ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=div_stats, x="division", y="total_rain", ax=ax, palette="Blues_d")
ax.set_title("Total Rainfall by Division (2015-2023)")
ax.set_ylabel("Total Rainfall (mm)")
plt.xticks(rotation=30)
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/rainfall_by_division.png", dpi=150)
plt.close(fig)

# ---------- 4. Yearly temperature trend (warming check) ----------
yearly_temp = df.groupby("year")["temp_c"].mean().reset_index()
fig, ax = plt.subplots(figsize=(8, 5))
sns.regplot(data=yearly_temp, x="year", y="temp_c", ax=ax, color="#C44E52")
ax.set_title("National Average Temperature by Year")
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/yearly_temp_trend.png", dpi=150)
plt.close(fig)

# ---------- 5. Correlation heatmap ----------
corr = df[["temp_c", "rainfall_mm", "humidity_pct", "wind_kmh"]].corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, vmin=-1, vmax=1)
ax.set_title("Correlation Between Weather Variables")
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/correlation_heatmap.png", dpi=150)
plt.close(fig)

# ---------- 6. Simple predictive model: predict rainfall from temp/humidity/wind/month ----------
model_df = df.copy()
model_df = pd.get_dummies(model_df, columns=["division"], drop_first=True)
features = ["temp_c", "humidity_pct", "wind_kmh", "month"] + [c for c in model_df.columns if c.startswith("division_")]
X = model_df[features]
y = model_df["rainfall_mm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(X_train, y_train)
preds = lr.predict(X_test)

mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"\n=== Rainfall Prediction Model (Linear Regression) ===")
print(f"MAE: {mae:.2f} mm | R²: {r2:.3f}")

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, preds, alpha=0.15, s=10, color="#4C72B0")
ax.plot([0, y_test.max()], [0, y_test.max()], "r--")
ax.set_xlabel("Actual Rainfall (mm)")
ax.set_ylabel("Predicted Rainfall (mm)")
ax.set_title(f"Predicted vs Actual Rainfall (R²={r2:.2f})")
fig.tight_layout()
fig.savefig(f"{IMG_DIR}/prediction_scatter.png", dpi=150)
plt.close(fig)

print("\nAll charts saved to images/. Done.")
