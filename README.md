# 生鲜即时零售缺货诊断、截断需求恢复、分位数预测与补货优化

> **作者**：赵一安（ZHAO YIAN）｜**数据来源**：叮咚买菜开源 [FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT)（`CC BY 4.0` 开放许可，7,869,549 行真实门店-SKU（最小存货单位）级时序面板）

本项目围绕生鲜即时零售中**“高频断货失销”与“过量备货报废”**的核心矛盾，基于 18 城、1,057 家门店、576 个生鲜 SKU、跨越 770 天（`2023-06-05 ~ 2025-07-13`）及官方 7 天盲测集（`2025-07-14 ~ 2025-07-20`）的真实小时级库存与销量数据，构建了从**大数据诊断 → 准实验促销因果评估 → 右删失需求恢复 → 多分位数预测 → 约束补货优化 → 官方盲测终审与 BI（商业智能）看板**的完整工业级数据闭环。

---

## 一、核心成果一览（全部经代码复现与统计置信区间核验）

| 业务模块 | 核心方法与工程动作 | 关键实测结果 |
|---|---|---|
| **M1 数据体检与识别核查** | DuckDB（嵌入式分析型数据库）列裁剪下推扫描 787 万行；`activity_flag × discount` 四格排查与共同支撑核查 | 0.70s 扫完 787 万行（大盘 6–22 点缺货率 **`22.16%`**）；揪出 `131.8 万` 行隐性微折（缺货率 `18.05%`）防对照组污染；确认 75.09% 商品高频反复促销，否决传统单次 DID |
| **M2 三维缺货诊断** | 空间帕累托“体量 vs 强度”拆分；24 小时三口径删失对比；按变量真实处理粒度做 Newey-West / 固定效应聚类检验 | 破除“伪帕累托”，锁定重灾大类 **`25 (29.16%) / 18 / 19 / 2`**；**「早有晚断」贡献 `54.12%` 缺货小时**（算法主攻），**「开盘/全天断供」占 `33.11%`**（上游履约）；周末及节假日 **`+1.49 pp`**、高降水 **`+1.35 pp`** 均显著推高缺货 |
| **M3 促销准实验评估** | 干净局部事件窗 `[-3, +3]` 堆叠 DID（双重差分）+ 留一法/固定 7 天纯净原价对照 + `(city_id, event_dt)` 聚类 95% CI（置信区间） | 促前平行趋势完全通过；促销开启日销量净增 **`+0.3658 ± 0.0957`**（约 `+33%`）、缺货 **`+4.86 ± 0.91 pp`**，次日缺货冲顶 **`+6.88 ± 0.94 pp`**（深度大促高达 **`+10.61 pp`**），实证连促次日实销回落由严重缺货截断驱动 |
| **M4 需求恢复与分位数预测** | 小时曲线比例放大（剔除卖断前最后有货 2.1x 尖峰小时）；严格 `shift(1)` 防泄漏特征；LightGBM（轻量梯度提升树）与 5 种子 PyTorch LSTM（长短期记忆网络，RTX 4080 GPU）消融 | 内生卖断回测偏差由 `+11.1%~+13.7%` 压降至 **`-0.7%~+5.9%`**；恢复 LightGBM 将全量分位覆盖率校准至标称水平（`P50/P70/P80/P90 = 47.5%/66.1%/76.4%/86.4%`），黄金 `P50` 较未恢复降 `5.1%`，兼顾精度与推理效率（生产主推） |
| **M5 报童与 Gurobi 约束补货** | 单期报童 + Gurobi 6 分位 SAA（样本均值近似）预算分配 + 拉格朗日乘子精确核对（误差 `5.68e-14`）+ 两维敏感性与失败案例熔断 | 28 天验证集上，恢复 LightGBM + 报童较朴素基线降本 **`+50.48%`**、较未恢复降本 **`+19.09%`**；**70% 紧预算 + 异质毛利**下 Gurobi 较等比 70 折实省 **`+12.18%`**（高毛利 A 留存 `83.7%`、低毛利 C 砍至 `18.9%`） |
| **官方 7 天盲测终审 (`eval.parquet`)** | 全量 `src/` 模块与超参在盲测前于 Git 冻结后重训，在 `2025-07-14 ~ 2025-07-20` 执行唯一一次终审（90 店聚类 95% CI） | 逐日滚动协议下，恢复 LightGBM 满足率达 **`88.41%`**，较朴素降本 **`+41.90%` (`[+39.90%, +43.88%]`)**、较未恢复降本 **`+10.70%` (`[+8.23%, +12.88%]`)**；紧预算异质毛利场景 Gurobi 再省 **`+6.74%`** |
| **M6 慢查询优化 & M7 看板** | DuckDB 四类慢查询 `EXPLAIN ANALYZE` 基准测试；Power BI 星型模型（1 事实表 + 3 维度表 + 8 个 DAX 动态度量值） | 列裁剪下推 **`9.2x`**、Hive 按月分区裁剪 **`43.5x`**、先聚合再关联 **`20.9x`**、DWS 预聚合宽表 **`120.8x`**（`1,150.3 ms → 9.5 ms`）支撑 Power BI 秒级交互 |

---

## 二、Power BI 经营诊断看板预览

基于 M6 沉淀的 17.3 万行 DWS 汇总事实表与星型模型构建，支持全网 vs 先导城、降雨强度、重灾品类等多维联动切片：

![Power BI 全网缺货与品类诊断看板预览](reports/dashboard_page1_preview.png)

> 详细星型模型结构、8 个 DAX（数据分析表达式）度量值公式与一页管理层结论见 [reports/dashboard_spec_and_insights.md](reports/dashboard_spec_and_insights.md)。

---

## 三、全链路技术架构

```mermaid
flowchart LR
    A["FreshRetailNet-LT<br/>787万行 Parquet"] --> B["M1/M2: DuckDB 下推聚合<br/>空间/时段/天气缺货诊断"]
    A --> C["M3: 干净事件窗堆叠 DID<br/>促销销量与缺货净效应"]
    B --> D["M4: 小时曲线需求恢复<br/>剔除卖断前 2.1x 尖峰"]
    C --> D
    D --> E["M4: 防泄漏面板特征<br/>LightGBM / LSTM 多分位数"]
    E --> F["M5: 报童 + Gurobi SAA<br/>预算约束补货 & 熔断兜底"]
    F --> G["Hold-Out 盲测终审<br/>eval.parquet 90店聚类CI"]
    B --> H["M6/M7: DWS宽表 (120.8x)<br/>Power BI 星型诊断看板"]
```

---

## 四、目录结构

```text
project1/
├── README.md                                          # 项目总览、核心实测指标与复现指引
├── src/                                               # 生产级可复用 Python 模块（盲测前冻结）
│   ├── __init__.py
│   ├── data_loader.py                                 # DuckDB 按城/按时间窗列裁剪读取
│   ├── demand_recovery.py                             # 小时级右删失需求恢复（含卖断尖峰剔除）
│   ├── features.py                                    # 严格 shift(1) 防泄漏面板滞后与滚动特征
│   └── replenishment.py                               # 报童评估、Gurobi SAA 求解器与精确分数背包核对
├── notebooks/                                         # 端到端实验与诊断笔记本（含完整运行输出与图表）
│   ├── 01_data_audit_and_promo_check.ipynb            # M1: 全量体检、隐性微折排查、共同支撑与样本城选型
│   ├── 02_stockout_diagnosis.ipynb                    # M2: 空间帕累托、24h 三口径删失与稳健统计检验
│   ├── 03_promo_effect_analysis.ipynb                 # M3: 堆叠事件窗 DID、剂量反应、固定对照与机制探针
│   ├── 04_demand_recovery_and_forecasting.ipynb       # M4-1: 需求恢复、外生/内生截断回测与 LightGBM 多分位数
│   ├── 04b_pytorch_lstm_gpu.ipynb                     # M4-2: 5 种子独立早停 PyTorch LSTM (GPU) 基准对比
│   ├── 05_replenishment_sim_and_failure_cases.ipynb   # M5: 报童仿真、Gurobi 预算优化、两维敏感性与失败熔断
│   └── 06_holdout_blind_test.ipynb                    # 官方 eval.parquet 7 天盲测终审（协议 A & B）
├── sql/
│   └── slow_query_optimization_benchmark.sql          # M6: 787 万行 DuckDB 慢查询优化与执行计划基准测试
└── reports/
    ├── metrics_definition.md                          # 核心指标口径字典（v1.1 校准版）
    ├── dashboard_spec_and_insights.md                 # M7: Power BI 星型模型规格书与管理层一页结论
    ├── dashboard_page1_preview.png                    # Power BI 经营诊断看板高清预览图
    └── fresh_retail_theme.json                        # Power BI 定制视觉主题配置
```

---

## 五、环境配置与复现步骤

1. **依赖环境**：Python 3.11+（本项目运行于 Python 3.13），核心依赖包：
   - 数据与统计：`duckdb`、`pandas`、`numpy`、`scipy`、`statsmodels`、`pyarrow`
   - 建模与优化：`lightgbm`、`scikit-learn`、`torch`（可选 CUDA GPU）、`gurobipy`
   - 可视化：`matplotlib`、`seaborn`
2. **获取原始数据**：从 HuggingFace 下载 [Dingdong-Inc/FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT) 中的 `train.parquet` 与 `eval.parquet`，放置于工作区上级目录 `../data/FreshRetailNet-LT/data/`（原始数据约 315 MB，已通过 `.gitignore` 排除出代码仓库）。
3. **顺序运行**：
   - 按 `notebooks/01` → `02` → `03` → `04` → `04b` → `05` → `06` 顺序执行即可完整复现全部诊断图表、模型指标与盲测结果；
   - 运行 `sql/slow_query_optimization_benchmark.sql` 需先由 `04` 或脚本生成分区目录 `data_cache/train_part_ym/` 与 `data_cache/dws_city_cat_daily.parquet`。

---

## 六、数据与方法论边界声明

1. **归一化销量口径**：原始字段 `sale_amount` 与 `hours_sale` 经官方全局脱敏归一化，非物理件数或人民币金额；本项目所有成本与收益均以**归一化成本指数、相对百分比降幅及聚类 95% CI** 汇报，绝不编造货币金额。
2. **离线反事实补货仿真**：数据集提供小时级缺货状态（`1=缺货, 0=有货`）但无期初物理库存与真实报废流水；补货模块定位为**基于恢复需求与参数化成本比的单期报童 / 门店预算约束离线仿真**，并通过两维敏感性矩阵显式划定优化器生效边界。
3. **因果识别诚实原则**：促销净效应基于干净局部事件窗堆叠 DID 与固定 7 天纯净原价对照估计，同时如实披露大促高缺货下观测实销为真实需求净增的保守下界，以及同仓共享履约产能可能带来的微弱溢出威胁。

---

## 七、AI（人工智能）协作边界说明

本项目采用人机协同方式开发：
- **作者主导**：业务问题拆解、指标口径定义与字段核查、促销因果识别策略设计、右删失恢复假设与内生偏差修正、防泄漏特征与模型消融选型、运筹优化边界探索及全部业务结论撰写。
- **AI 辅助**：工程目录脚手架搭建、重复性绘图与模板代码生成、代码规范审查与文档排版（全部实验代码、统计检验与核心指标均经作者本地独立运行核验）。
