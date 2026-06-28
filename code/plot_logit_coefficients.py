import pandas as pd
import matplotlib.pyplot as plt

# 读取系数表
df = pd.read_csv("logit_date_split_coefficients.csv")

# 去掉常数项
df = df[df["variable"] != "const"].copy()

# 变量名美化
name_map = {
    "inflation_yoy": "Inflation YoY",
    "ip_yoy": "Industrial Production YoY",
    "exrate_change": "Exchange Rate Change",
    "brent": "Brent Oil Price"
}
df["variable"] = df["variable"].map(name_map)

# 按系数排序
df = df.sort_values("coef")

# 画图
plt.figure(figsize=(8, 5))
plt.barh(df["variable"], df["coef"])
plt.axvline(x=0, linestyle="--")

plt.title("Benchmark Logit Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("")
plt.tight_layout()

plt.savefig("figure_logit_coefficients.png", dpi=300)
plt.close()

print("Finished. Saved figure:")
print("- figure_logit_coefficients.png")