import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. 读取数据
df = pd.read_csv("final_modeling_table_v1.csv")

# 2. 选择变量
y = df["future_event_3m"]
X = df[["inflation_yoy", "ip_yoy", "exrate_change", "brent"]]

# 3. 加常数项
X = sm.add_constant(X)

# 4. 按时间排序
df = df.sort_values(["date", "country"]).reset_index(drop=True)
X = X.loc[df.index]
y = y.loc[df.index]

# 5. 时间切分：前 80% 训练，后 20% 测试
split_idx = int(len(df) * 0.8)

X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

# 6. 拟合 Logit
model = sm.Logit(y_train, X_train)
result = model.fit()

# 7. 打印回归结果
print(result.summary())

# 8. 预测测试集概率
y_prob = result.predict(X_test)

# 9. 先用 0.5 做默认阈值
y_pred = (y_prob >= 0.5).astype(int)

# 10. 评价结果
print("\nAUC:", roc_auc_score(y_test, y_prob))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))