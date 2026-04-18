# 项目运行结果数据汇总

> 以下数据来自 `python main.py` 的最新运行输出（`bba47yyme.output`），用于报告撰写与成员分工参考。

---

## 1. 数据规模

| 项目 | 数值 |
|------|------|
| 1. 原始 CSV 总行数 | **1,330,816** |
| 2. 采样后总行数 | **49,967** |
| 3. 训练集行数 | **38,536** |
| 4. 测试集行数 | **11,431** |
| 5. 总 profile_id 数 | **69** |
| 6. 训练集 profile_id 数 | **55** |
| 7. 测试集 profile_id 数 | **14** |

**训练/测试划分比例**：77.1% / 22.9%（按 session 级别分割）

**训练集 profile_ids**：
`[3, 4, 5, 8, 9, 10, 13, 15, 16, 17, 18, 19, 21, 23, 24, 27, 29, 30, 31, 32, 36, 41, 42, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 57, 58, 60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 72, 73, 74, 75, 76, 78, 79, 80, 81]`

**测试集 profile_ids**：
`[2, 6, 7, 11, 12, 14, 20, 26, 43, 45, 56, 59, 65, 71]`

---

## 2. 最优 K-Means (k=8) 各簇样本数

> 聚类在训练集采样子集（8,000 样本）上进行。Silhouette Score = **0.3026**

| Cluster | 样本数 | 占比 |
|---------|--------|------|
| 8. Cluster 0 | **669** | 8.4% |
| Cluster 1 | **1,587** | 19.8% |
| Cluster 2 | **1,594** | 19.9% |
| Cluster 3 | **746** | 9.3% |
| Cluster 4 | **702** | 8.8% |
| Cluster 5 | **724** | 9.0% |
| Cluster 6 | **1,005** | 12.6% |
| Cluster 7 | **973** | 12.2% |

---

## 3. 数据清洗

| 项目 | 数值 |
|------|------|
| 9. Cleaning 前总缺失值数 | **0** |
| 10. Cleaning 后总缺失值数 | **0** |

**说明**：PMSM 数据集质量极高，无缺失值、无重复行、无物理异常温度。代码中的清洗逻辑（ffill/bfill、异常值边界检测）均正常执行但无实际操作发生。

---

## 4. 特征重要性排名

### 11. Random Forest 前 5 个重要特征（按重要性降序）

| 排名 | 特征名称 | Importance |
|-----|---------|-----------|
| 1 | **stator_tooth** | 0.6374 |
| 2 | **stator_yoke** | 0.0932 |
| 3 | **coolant_ambient_diff** | 0.0508 |
| 4 | **ambient** | 0.0435 |
| 5 | **i_q** | 0.0318 |

### 12. Ridge Regression 绝对值前 5 个系数特征（按绝对值降序）

| 排名 | 特征名称 | 系数 |
|-----|---------|------|
| 1 | **coolant** | +581.02 |
| 2 | **coolant_ambient_diff** | −576.00 |
| 3 | **stator_tooth** | +88.50 |
| 4 | **ambient** | −51.51 |
| 5 | **stator_yoke** | −32.62 |

**注**：Ridge 的 `coolant` 和 `coolant_ambient_diff` 系数几乎相互抵消（+581 vs −576），这是因为 `coolant_ambient_diff = coolant − ambient`，两者存在线性依赖关系，Ridge 在 L2 正则化下将系数分布在相关特征之间。

---

## 5. 特征索引参照表

| Feature[i] | 特征名 |
|-----------|--------|
| 0 | u_q |
| 1 | coolant |
| 2 | stator_winding |
| 3 | u_d |
| 4 | stator_tooth |
| 5 | motor_speed |
| 6 | i_d |
| 7 | i_q |
| 8 | stator_yoke |
| 9 | ambient |
| 10 | current_magnitude |
| 11 | voltage_magnitude |
| 12 | apparent_power |
| 13 | stator_coolant_diff |
| 14 | coolant_ambient_diff |

---

## 6. 补充关键指标（供报告使用）

### 模型最终测试集性能

| 模型 | RMSE (°C) | MAE (°C) | R² | MAPE (%) |
|------|----------|---------|-----|---------|
| **Ridge Regression** (最优) | 6.36 | 4.92 | **0.8928** | 9.21 |
| Random Forest | 8.34 | 6.27 | 0.8157 | 11.31 |
| KNN Regressor | 9.92 | 7.38 | 0.7391 | 13.52 |

### 最优超参数

- **Ridge**: `alpha = 0.01`
- **KNN**: `n_neighbors=3, weights='distance', metric='manhattan'`
- **Random Forest**: `n_estimators=50, max_depth=20, min_samples_leaf=5`

### 聚类结果对比

| 方法 | 最优配置 | Silhouette Score |
|------|---------|-----------------|
| K-Means | k=8 | **0.3026** |
| Agglomerative | linkage=average, n=3 | 0.2383 |
