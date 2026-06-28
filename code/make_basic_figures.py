import pandas as pd
import matplotlib.pyplot as plt

# 读取主表
df = pd.read_csv("main_panel_5countries_with_energy_and_labels.csv")

# 把 date 转成日期格式
df["date"] = pd.to_datetime(df["date"] + "-01")

# =========================
# 图 1：各国通胀同比时间序列图
# =========================
# 国家名称简化
country_name_map = {
    "Canada": "Canada",
    "China, People's Republic of": "China",
    "Japan": "Japan",
    "United Kingdom": "UK",
    "United States": "US"
}

plt.figure(figsize=(12, 6))

for country in df["country"].unique():
    temp = df[df["country"] == country]
    plt.plot(
        temp["date"],
        temp["inflation_yoy"],
        label=country_name_map.get(country, country)
    )

plt.title("Year-on-Year Inflation by Country")
plt.xlabel("Date")
plt.ylabel("Inflation YoY (%)")
plt.legend()
plt.tight_layout()
plt.savefig("figure_1_inflation_yoy_by_country.png", dpi=300)
plt.close()

# =========================
# 图 2：Brent 与平均通胀对比图
# =========================
avg_inf = (
    df.groupby("date", as_index=False)["inflation_yoy"]
    .mean()
    .rename(columns={"inflation_yoy": "avg_inflation_yoy"})
)

brent_df = (
    df[["date", "brent"]]
    .drop_duplicates()
    .sort_values("date")
)

merged_plot = pd.merge(avg_inf, brent_df, on="date", how="inner")

fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.plot(merged_plot["date"], merged_plot["avg_inflation_yoy"], label="Average Inflation YoY")
ax1.set_xlabel("Date")
ax1.set_ylabel("Average Inflation YoY (%)")

ax2 = ax1.twinx()
ax2.plot(merged_plot["date"], merged_plot["brent"], linestyle="--", label="Brent")
ax2.set_ylabel("Brent Price")

plt.title("Brent Oil Price and Average Inflation: Descriptive Comparison")
fig.tight_layout()
plt.savefig("figure_2_brent_vs_avg_inflation.png", dpi=300)
plt.close()

# =========================
# 图 3：高通胀事件分布图
# =========================
event_df = pd.read_csv("final_modeling_table_v1.csv")

event_counts = event_df["future_event_3m"].value_counts().sort_index()

# 把 0/1 改成更清楚的标签
labels = ["No event", "High-inflation event"]

plt.figure(figsize=(6, 5))
plt.bar(labels, event_counts.values)
plt.title("Distribution of Future High-Inflation Events")
plt.xlabel("Event category")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("figure_3_event_distribution.png", dpi=300)
plt.close()

print("Finished. Saved figures:")
print("- figure_1_inflation_yoy_by_country.png")
print("- figure_2_brent_vs_avg_inflation.png")
print("- figure_3_event_distribution.png")