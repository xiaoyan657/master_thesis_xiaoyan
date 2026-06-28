import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    auc
)

# =====================================
# 1. 读取数据
# =====================================
df = pd.read_csv("final_modeling_table_v1.csv")

# 日期格式
df["date"] = pd.to_datetime(df["date"] + "-01")

# 只保留需要的列
df = df[["country", "date", "future_event_3m", "inflation_yoy"]].copy()

# 删除缺失值
df = df.dropna().copy()

# 提取年份
df["year"] = df["date"].dt.year

# 排序
df = df.sort_values(["date", "country"]).reset_index(drop=True)

# =====================================
# 2. expanding window 设置
#    例子：
#    train 到 2014，test 2015
#    train 到 2015，test 2016
#    ...
# =====================================
start_test_year = 2015
end_test_year = df["year"].max()

all_predictions = []
all_metrics = []

# =====================================
# 3. expanding window 循环
# =====================================
for test_year in range(start_test_year, end_test_year + 1):
    train_df = df[df["year"] < test_year].copy()
    test_df = df[df["year"] == test_year].copy()

    # 跳过空集
    if train_df.empty or test_df.empty:
        continue

    # 确保 train 里既有 0 也有 1
    if train_df["future_event_3m"].nunique() < 2:
        print(f"Skip {test_year}: training target has only one class.")
        continue

    # 只用 inflation_yoy
    X_train = sm.add_constant(train_df[["inflation_yoy"]], has_constant="add")
    y_train = train_df["future_event_3m"]

    X_test = sm.add_constant(test_df[["inflation_yoy"]], has_constant="add")
    y_test = test_df["future_event_3m"]

    # 拟合 Logit
    model = sm.Logit(y_train, X_train)

    try:
        result = model.fit(disp=False)
    except Exception as e:
        print(f"Model failed for test year {test_year}: {e}")
        continue

    # 概率预测
    y_prob = result.predict(X_test)

    # 先用 0.5 作为默认分类阈值
    y_pred = (y_prob >= 0.5).astype(int)

    # 年度指标
    year_metrics = {
        "test_year": test_year,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "event_rate_test": y_test.mean()
    }

    # AUC 要求 test 中至少有两类
    if y_test.nunique() == 2:
        year_metrics["auc"] = roc_auc_score(y_test, y_prob)
    else:
        year_metrics["auc"] = np.nan

    year_metrics["precision"] = precision_score(y_test, y_pred, zero_division=0)
    year_metrics["recall"] = recall_score(y_test, y_pred, zero_division=0)
    year_metrics["f1"] = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    year_metrics["tn"] = int(cm[0, 0])
    year_metrics["fp"] = int(cm[0, 1])
    year_metrics["fn"] = int(cm[1, 0])
    year_metrics["tp"] = int(cm[1, 1])

    all_metrics.append(year_metrics)

    # 保存预测结果
    temp_pred = test_df.copy()
    temp_pred["pred_prob_ar1"] = y_prob
    temp_pred["pred_class_05_ar1"] = y_pred
    temp_pred["train_end_year"] = test_year - 1
    all_predictions.append(temp_pred)

    print(f"Finished test year {test_year}")

# =====================================
# 4. 合并所有 out-of-sample 预测
# =====================================
if len(all_predictions) == 0:
    raise ValueError("No valid expanding-window predictions were generated.")

pred_df = pd.concat(all_predictions, ignore_index=True)
metrics_df = pd.DataFrame(all_metrics)

# 保存
pred_df.to_csv("ar1_expanding_test_predictions.csv", index=False)
metrics_df.to_csv("ar1_expanding_yearly_metrics.csv", index=False)

# =====================================
# 5. 总体 out-of-sample 指标
# =====================================
y_true_all = pred_df["future_event_3m"]
y_prob_all = pred_df["pred_prob_ar1"]
y_pred_all = pred_df["pred_class_05_ar1"]

overall = {}

if y_true_all.nunique() == 2:
    overall["auc"] = roc_auc_score(y_true_all, y_prob_all)
else:
    overall["auc"] = np.nan

overall["precision"] = precision_score(y_true_all, y_pred_all, zero_division=0)
overall["recall"] = recall_score(y_true_all, y_pred_all, zero_division=0)
overall["f1"] = f1_score(y_true_all, y_pred_all, zero_division=0)

cm_all = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
overall["tn"] = int(cm_all[0, 0])
overall["fp"] = int(cm_all[0, 1])
overall["fn"] = int(cm_all[1, 0])
overall["tp"] = int(cm_all[1, 1])

overall_df = pd.DataFrame([overall])
overall_df.to_csv("ar1_expanding_overall_metrics.csv", index=False)

print("\nOverall expanding-window AR(1)-style results:")
print(overall_df)

# =====================================
# 6. ROC Curve
# =====================================
if y_true_all.nunique() == 2:
    fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: AR(1)-Style Expanding Window")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure_ar1_expanding_roc.png", dpi=300)
    plt.close()

# =====================================
# 7. Precision-Recall Curve
# =====================================
if y_true_all.nunique() == 2:
    precision_vals, recall_vals, _ = precision_recall_curve(y_true_all, y_prob_all)
    pr_auc = auc(recall_vals, precision_vals)

    plt.figure(figsize=(6, 5))
    plt.plot(recall_vals, precision_vals, label=f"PR AUC = {pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve: AR(1)-Style Expanding Window")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure_ar1_expanding_pr.png", dpi=300)
    plt.close()

# =====================================
# 8. 年度 AUC / F1 简单图
# =====================================
plt.figure(figsize=(8, 5))
plt.plot(metrics_df["test_year"], metrics_df["auc"], marker="o", label="AUC")
plt.plot(metrics_df["test_year"], metrics_df["f1"], marker="o", label="F1")
plt.xlabel("Test Year")
plt.ylabel("Score")
plt.title("AR(1)-Style Expanding Window Performance by Year")
plt.legend()
plt.tight_layout()
plt.savefig("figure_ar1_expanding_yearly_performance.png", dpi=300)
plt.close()

print("\nCreated files:")
print("- ar1_expanding_test_predictions.csv")
print("- ar1_expanding_yearly_metrics.csv")
print("- ar1_expanding_overall_metrics.csv")
print("- figure_ar1_expanding_roc.png")
print("- figure_ar1_expanding_pr.png")
print("- figure_ar1_expanding_yearly_performance.png")