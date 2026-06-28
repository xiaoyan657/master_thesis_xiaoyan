import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
panel = pd.read_csv("final_modeling_table_v1.csv")
dist_df = pd.read_csv("cepii_geodist_selected_columns.csv")

# =========================
# 2. 定义国家和 ISO 代码
# =========================
country_to_iso = {
    "Canada": "CAN",
    "China, People's Republic of": "CHN",
    "Japan": "JPN",
    "United Kingdom": "GBR",
    "United States": "USA"
}

# 图里更短的名字
country_short = {
    "Canada": "Canada",
    "China, People's Republic of": "China",
    "Japan": "Japan",
    "United Kingdom": "UK",
    "United States": "US"
}

countries = list(country_to_iso.keys())
isos = list(country_to_iso.values())

# 保证 panel 只保留这 5 个国家
panel = panel[panel["country"].isin(countries)].copy()

# =========================
# 3. 从 CEPII 距离表中筛选这 5 个国家
# =========================
sub_dist = dist_df[
    dist_df["iso_o"].isin(isos) & dist_df["iso_d"].isin(isos)
].copy()

# 建立 ISO -> country 反向映射
iso_to_country = {v: k for k, v in country_to_iso.items()}

sub_dist["country_o"] = sub_dist["iso_o"].map(iso_to_country)
sub_dist["country_d"] = sub_dist["iso_d"].map(iso_to_country)

# 构造距离矩阵
dist_mat = sub_dist.pivot(index="country_o", columns="country_d", values="dist")

# 按固定顺序排序
dist_mat = dist_mat.loc[countries, countries]

print("Distance matrix:")
print(dist_mat)

# =========================
# 4. 构造空间权重矩阵 W
#    使用 inverse-distance:
#    w_ij = (1 / d_ij) / sum_j (1 / d_ij), i != j
# =========================
W = dist_mat.copy().astype(float)

# 对角线设为 NaN，避免自己到自己
for c in countries:
    W.loc[c, c] = np.nan

# 取倒数
W = 1 / W

# 对角线重新设为 0
W = W.fillna(0)

# 行标准化（每一行加总为 1）
W = W.div(W.sum(axis=1), axis=0)

print("\nSpatial weight matrix W:")
print(W)

# 保存 W
W_save = W.copy()
W_save.index = [country_short[c] for c in W_save.index]
W_save.columns = [country_short[c] for c in W_save.columns]
W_save.to_csv("spatial_weight_matrix_5countries.csv", encoding="utf-8-sig")

# =========================
# 5. 画 heatmap
# =========================
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(W.values, cmap="Blues")

ax.set_xticks(range(len(countries)))
ax.set_yticks(range(len(countries)))
ax.set_xticklabels([country_short[c] for c in countries], rotation=45, ha="right")
ax.set_yticklabels([country_short[c] for c in countries])

# 在格子中间写数值
for i in range(len(countries)):
    for j in range(len(countries)):
        ax.text(j, i, f"{W.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=10)

ax.set_title("Distance-Based Spatial Weight Matrix (W)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig("spatial_weight_heatmap.png", dpi=300)
plt.close()

# =========================
# 6. 构造 spatial lag of inflation
#    W_inflation_it = sum_j w_ij * inflation_jt
# =========================
panel["date"] = pd.to_datetime(panel["date"])

# 先把 inflation_yoy 转成 date × country 的宽表
inflation_wide = panel.pivot(index="date", columns="country", values="inflation_yoy")

# 保证列顺序和 W 一致
inflation_wide = inflation_wide[countries]

# 用矩阵乘法构造空间滞后
# 每一行是某个月，各列是各国 inflation
# spatial_lag = inflation_wide @ W.T
spatial_lag_values = inflation_wide.values @ W.values.T

spatial_lag_df = pd.DataFrame(
    spatial_lag_values,
    index=inflation_wide.index,
    columns=countries
)

# 转成长表
spatial_lag_long = spatial_lag_df.stack().reset_index()
spatial_lag_long.columns = ["date", "country", "W_inflation"]

# 合并回主表
panel_spatial = panel.merge(spatial_lag_long, on=["date", "country"], how="left")

# 恢复 date 格式
panel_spatial["date"] = panel_spatial["date"].dt.strftime("%Y-%m")

# 保存新表
panel_spatial.to_csv("final_modeling_table_v1_with_spatial.csv", index=False, encoding="utf-8-sig")

print("\nDone!")
print("Created files:")
print("1. spatial_weight_matrix_5countries.csv")
print("2. spatial_weight_heatmap.png")
print("3. final_modeling_table_v1_with_spatial.csv")