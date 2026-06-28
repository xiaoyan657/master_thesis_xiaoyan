import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 读取数据
# =========================
main_df = pd.read_csv("main_panel_5countries_with_energy_and_labels.csv")
model_df = pd.read_csv("final_modeling_table_v1.csv")
pred_df = pd.read_csv("logit_date_split_test_predictions.csv")

# 统一日期格式
main_df["date"] = pd.to_datetime(main_df["date"] + "-01")

# =========================
# 图 1：五国高通胀事件率对比图
# =========================
country_event_rate = (
    model_df.groupby("country", as_index=False)["future_event_3m"]
    .mean()
    .rename(columns={"future_event_3m": "event_rate"})
)

# 国家名称简化
country_name_map = {
    "Canada": "Canada",
    "China, People's Republic of": "China",
    "Japan": "Japan",
    "United Kingdom": "UK",
    "United States": "US"
}
country_event_rate["country"] = country_event_rate["country"].map(lambda x: country_name_map.get(x, x))

plt.figure(figsize=(8, 5))
bars = plt.bar(
    country_event_rate["country"],
    country_event_rate["event_rate"],
    edgecolor="black",
    linewidth=1
)

plt.title("High-Inflation Event Rate by Country")
plt.xlabel("Country")
plt.ylabel("Event Rate")
plt.ylim(0, country_event_rate["event_rate"].max() + 0.02)

# 在柱子上方加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.003,
        f"{height:.3f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()
plt.savefig("figure_4_event_rate_by_country.png", dpi=300)
plt.close()

# =========================
# 图 2：Threshold scan
# 使用 logit_date_split_test_predictions.csv
# 需要其中有:
#   future_event_3m
#   pred_prob
# =========================
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

results = []

y_true = pred_df["future_event_3m"]

for th in thresholds:
    y_pred = (pred_df["pred_prob"] >= th).astype(int)

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    results.append({
        "threshold": th,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

threshold_df = pd.DataFrame(results)
threshold_df.to_csv("threshold_scan_results.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(threshold_df["threshold"], threshold_df["precision"], marker="o", label="Precision")
plt.plot(threshold_df["threshold"], threshold_df["recall"], marker="o", label="Recall")
plt.plot(threshold_df["threshold"], threshold_df["f1"], marker="o", label="F1")
plt.title("Threshold Scan for Benchmark Logit")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.savefig("figure_5_threshold_scan.png", dpi=300)
plt.close()

# =========================
# 图 3：Brent 分组分析
# 用 main_df 按 Brent 三分位分组
# 比较:
#   平均 inflation_yoy
#   future_event_3m 的发生率
# =========================
brent_df = main_df.copy()

# 删掉分析需要的缺失值
brent_df = brent_df.dropna(subset=["brent", "inflation_yoy", "future_event_3m"]).copy()

# 三分位分组
brent_df["brent_group"] = pd.qcut(brent_df["brent"], q=3, labels=["Low Brent", "Medium Brent", "High Brent"])

brent_summary = (
    brent_df.groupby("brent_group", as_index=False)
    .agg(
        avg_inflation_yoy=("inflation_yoy", "mean"),
        event_rate=("future_event_3m", "mean")
    )
)

brent_summary.to_csv("brent_group_summary.csv", index=False)

# 图 3A：不同 Brent 组的平均通胀
plt.figure(figsize=(8, 5))
plt.bar(brent_summary["brent_group"], brent_summary["avg_inflation_yoy"])
plt.title("Average Inflation by Brent Price Group")
plt.xlabel("Brent Group")
plt.ylabel("Average Inflation YoY (%)")
plt.tight_layout()
plt.savefig("figure_6_brent_group_avg_inflation.png", dpi=300)
plt.close()

# 图 3B：不同 Brent 组的事件率
plt.figure(figsize=(8, 5))
plt.bar(brent_summary["brent_group"], brent_summary["event_rate"])
plt.title("High-Inflation Event Rate by Brent Price Group")
plt.xlabel("Brent Group")
plt.ylabel("Event Rate")
plt.tight_layout()
plt.savefig("figure_7_brent_group_event_rate.png", dpi=300)
plt.close()

print("Finished. Created files:")
print("- figure_4_event_rate_by_country.png")
print("- threshold_scan_results.csv")
print("- figure_5_threshold_scan.png")
print("- brent_group_summary.csv")
print("- figure_6_brent_group_avg_inflation.png")
print("- figure_7_brent_group_event_rate.png")