import pandas as pd
import matplotlib.pyplot as plt

# 读取指标表
df = pd.read_csv("logit_date_split_metrics.csv")

# 取出混淆矩阵数字
tn = int(df.loc[0, "tn"])
fp = int(df.loc[0, "fp"])
fn = int(df.loc[0, "fn"])
tp = int(df.loc[0, "tp"])

cm = [[tn, fp],
      [fn, tp]]

# 画图
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm)

# 坐标轴标签
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted 0", "Predicted 1"])
ax.set_yticklabels(["Actual 0", "Actual 1"])

# 在格子里写数字
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14)

ax.set_title("Confusion Matrix: Benchmark Logit")
plt.tight_layout()

# 保存图片
plt.savefig("figure_confusion_matrix.png", dpi=300)
plt.close()

print("Finished. Saved figure:")
print("- figure_confusion_matrix.png")