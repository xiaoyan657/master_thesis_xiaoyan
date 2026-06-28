import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv("final_modeling_table_v1_with_spatial.csv")

features = ["inflation_yoy", "ip_yoy", "exrate_change", "brent", "W_inflation"]
target = "future_event_3m"

df = df[["country", "date", target] + features].dropna().copy()

# =========================
# 2. 按日期切分
# =========================
train_df = df[df["date"] < "2019-01"].copy()
test_df = df[df["date"] >= "2019-01"].copy()

X_train = sm.add_constant(train_df[features], has_constant="add")
y_train = train_df[target]

X_test = sm.add_constant(test_df[features], has_constant="add")
y_test = test_df[target]

# =========================
# 3. 正则化 Logit
# =========================
model = sm.Logit(y_train, X_train)
result = model.fit_regularized(disp=False)

# =========================
# 4. 预测
# =========================
y_prob = result.predict(X_test)
y_pred = (y_prob >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4, output_dict=True)

# 系数表
coef_df = pd.DataFrame({
    "variable": result.params.index,
    "coef": result.params.values
})
coef_df.to_csv("logit_spatial_regularized_coefficients.csv", index=False)

# 指标表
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
metrics_df.to_csv("logit_spatial_regularized_metrics.csv", index=False)

# 预测表
pred_df = test_df.copy()
pred_df["pred_prob"] = y_prob
pred_df["pred_class_05"] = y_pred
pred_df.to_csv("logit_spatial_regularized_test_predictions.csv", index=False)

print("\nAUC:", auc)
print("\nConfusion Matrix:")
print(cm)

print("\nCreated files:")
print("- logit_spatial_regularized_coefficients.csv")
print("- logit_spatial_regularized_metrics.csv")
print("- logit_spatial_regularized_test_predictions.csv")