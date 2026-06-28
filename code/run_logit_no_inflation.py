import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

# 1. 读取建模表
df = pd.read_csv("final_modeling_table_v1.csv")

# 2. 按日期切分训练集和测试集
train_df = df[df["date"] < "2019-01"].copy()
test_df = df[df["date"] >= "2019-01"].copy()

# 3. 去掉 inflation_yoy，只保留这 3 个变量
features = ["ip_yoy", "exrate_change", "brent"]

X_train = sm.add_constant(train_df[features], has_constant="add")
y_train = train_df["future_event_3m"]

X_test = sm.add_constant(test_df[features], has_constant="add")
y_test = test_df["future_event_3m"]

# 4. 拟合 Logit 模型
model = sm.Logit(y_train, X_train)
result = model.fit()

# 5. 测试集预测概率
y_prob = result.predict(X_test)

# 6. 默认 0.5 阈值生成预测类别
y_pred = (y_prob >= 0.5).astype(int)

# 7. 评价指标
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4, output_dict=True)

# -----------------------------
# 输出文件 1：系数表
# -----------------------------
coef_df = pd.DataFrame({
    "variable": result.params.index,
    "coef": result.params.values,
    "std_err": result.bse.values,
    "z": result.tvalues.values,
    "p_value": result.pvalues.values
})
coef_df.to_csv("logit_no_inflation_coefficients.csv", index=False)

# -----------------------------
# 输出文件 2：指标表
# -----------------------------
metrics_df = pd.DataFrame([{
    "train_rows": len(train_df),
    "test_rows": len(test_df),
    "test_auc": auc,
    "tn": int(cm[0, 0]),
    "fp": int(cm[0, 1]),
    "fn": int(cm[1, 0]),
    "tp": int(cm[1, 1]),
    "precision_class1": report["1"]["precision"],
    "recall_class1": report["1"]["recall"],
    "f1_class1": report["1"]["f1-score"],
    "accuracy": report["accuracy"]
}])
metrics_df.to_csv("logit_no_inflation_metrics.csv", index=False)

# -----------------------------
# 输出文件 3：测试集预测结果
# -----------------------------
pred_df = test_df.copy()
pred_df["pred_prob"] = y_prob
pred_df["pred_class_05"] = y_pred
pred_df.to_csv("logit_no_inflation_test_predictions.csv", index=False)

# 8. 打印结果
print(result.summary())

print("\nAUC:", auc)
print("\nConfusion Matrix:")
print(cm)

print("\nCreated files:")
print("- logit_no_inflation_coefficients.csv")
print("- logit_no_inflation_metrics.csv")
print("- logit_no_inflation_test_predictions.csv")