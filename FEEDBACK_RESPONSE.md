# 对组员意见的回复与改进记录

> 组员意见原文见 `意见.md`。本文件记录每条建议的评估结果和实际采取的行动。

---

## 总体评价

组员的意见**非常专业且有道理**，特别是关于 GroupKFold 的批评切中要害。我已经采纳了核心建议并实际修改了代码，下面逐条说明。

---

## 一、组员的三条核心建议评估

### 【建议 1】把调参 CV 改成 group-aware（GroupKFold）

**评价**：✅ **完全正确，必须采纳**

**理由**：
- 我们外层用 `GroupShuffleSplit` 做了 session-level 分割（避免训练-测试间的时序泄漏）
- 但内层 `GridSearchCV(cv=5)` 仍是普通 5-fold，会在训练集内部把同一 profile_id 的样本混入不同 fold
- 这导致**调参时的 CV 分数偏乐观**，因为模型在验证 fold 上其实"见过"相邻时刻的样本
- 这是方法学上的真实漏洞，老师如果看出来会扣分

**已采纳的改动**：

1. **`src/data_preprocessing.py`**: `split_by_session` 现在额外返回 `train_groups`（训练样本的 profile_id 数组）

2. **`src/models.py`**: 
   - 新增 `_make_cv()` 工厂函数，根据是否传入 groups 自动选择 `GroupKFold` 或 `KFold`
   - 三个 `train_*` 函数都新增 `train_groups` 参数
   - GridSearchCV 的 `cv=` 改为 `_make_cv(train_groups)`，并在 `.fit()` 中传入 `groups=train_groups`
   - KNN 采样时**同步采样 groups**，保证 GroupKFold 仍能正确分组

3. **`main.py` 和 `pipeline_demo.ipynb`**: 接收并传递 `train_groups`

**效果**：现在整套 pipeline 端到端 session-aware：
- 外层 train/test 分割：session-level ✅
- 内层 hyperparameter tuning CV：session-level ✅
- 终端会打印 `CV strategy: GroupKFold (5 folds)` 作为证据

---

### 【建议 2】把关键解释性结果自动导出为表

**评价**：✅ **有道理，已采纳**

**理由**：
- 报告写作时需要引用具体数值（特征重要性数字、Ridge 系数、cluster 大小等）
- 之前这些数据只在 console output 中，要从 1700 行日志里翻找
- 自动导出 CSV 让报告写作更高效，也提升 reproducibility

**已采纳的改动**：在 `main.py` 中新增 4 个自动导出表：

| 新增 CSV | 内容 |
|---------|------|
| `rf_feature_importance.csv` | Random Forest 全部 15 个特征的 importance（降序） |
| `ridge_coefficients.csv` | Ridge 全部 15 个系数 + 绝对值（降序） |
| `split_summary.csv` | 训练/测试集大小、profile 数量、ratio、profile 列表 |
| `cluster_sizes.csv` | K-Means 最优 k 下每个簇的样本数和占比 |

加上原有的 5 个表，现在共有 **9 个 CSV 表**，覆盖报告所有需要引用的数值。

---

### 【建议 3】对采样策略给出更明确说明

**评价**：✅ **部分采纳**

**理由**：
- 这条本质是"文档完善"建议，不是代码缺陷
- 我们其实已经在多处解释了采样原因（config.py 注释、main.py 注释、CODE_DOCUMENTATION.md）
- 但确实可以更明确

**已采纳的改动**：
- `main.py` 中的采样代码块注释已经包含三层 justification：
  1. 为什么必须采样（"4GB RAM 环境会 OOM"）
  2. 为什么按 profile_id 比例采样（保留 session 分布）
  3. 课程是否允许（引用了课件原话："sampling is allowed..."）
- 这部分**无需进一步代码改动**，但报告中需要在 §2.x 用 1-2 段话明确写出来

---

## 二、组员意见中需要澄清的地方

### 关于"采样后实验结果不再代表全量数据性能"

这个说法**部分准确**，但需要补充：
- 我们的采样是**按 profile_id 比例分层抽样**，每个 session 都被代表
- 全部 69 个 profile 都被保留（采样后 69 → 69）
- 因此结果代表的是"在保留全部 session 多样性的前提下的性能"，不是"随便抽几个 session"
- 这个差别在报告里要说清楚

---

## 三、实际修改的文件清单

| 文件 | 修改内容 |
|------|---------|
| `src/data_preprocessing.py` | `split_by_session` 返回值新增 `train_groups` |
| `src/models.py` | 新增 `_make_cv()`；三个训练函数支持 GroupKFold |
| `main.py` | 接收 `train_groups`；新增 4 个 CSV 自动导出 |
| `pipeline_demo.ipynb` | 同步更新调用方式 |

---

## 四、还没改的（建议在报告中处理而非代码）

### 采样的局限性陈述
应该在报告 §2 数据预处理章节明确写：
> "由于硬件限制（4GB RAM），我们对原始 133 万行数据按 profile_id 进行**比例分层抽样**至约 5 万行。该方法保留了全部 69 个 measurement session，每个 session 的样本数与其在原数据中的占比成正比。这一做法在课程讲义中被明确允许（'If the dataset is too large, sampling is allowed...'）。我们承认采样可能略微影响绝对性能数值，但保持了相对模型比较的有效性。"

### CV 策略的说明
报告中应明确写：
> "为了端到端避免 session 数据泄漏，我们采用了双层 group-aware 策略：（1）外层使用 `GroupShuffleSplit` 按 profile_id 分割训练/测试集；（2）内层在 `GridSearchCV` 中使用 `GroupKFold(n_splits=5)`，确保超参数调优时同一 session 的样本不会同时出现在训练 fold 和验证 fold 中。"

---

## 五、最终判断

**组员的意见是高质量的代码 review**，特别是 GroupKFold 这一条，是真正的方法学加分项。

改进后的代码状态：
- ✅ 严谨性：达到方法学最高标准（端到端 session-aware）
- ✅ 可复现性：所有关键数值都有 CSV 表可引用
- ✅ 可解释性：sampling、split、CV 三个关键决策都有明确文档

**冲满分把握进一步提升**。组员是个靠谱的合作者，建议未来继续认真听取他的意见。
