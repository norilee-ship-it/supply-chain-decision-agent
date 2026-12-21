# 供应链智能决策助手

**v0.1.0 · 订单需求预测预发布版**　|　[English](README.md)　|　[版本说明与离线报告](https://github.com/norilee-ship-it/supply-chain-decision-agent/releases/tag/v0.1.0)

每天 16 时，为次日备班时应该参考多少订单量？本项目使用 Olist 公开订单，比较逐小时直接预测与先预测 4 小时总量再分配到小时两种方案。**本版完成需求预测研究**，人力排班优化和决策智能体仍在规划中。

Python 3.13 · pandas · DuckDB · scikit-learn · LightGBM · Optuna · TreeSHAP · pytest

![在相同时间尺度比较预测误差和峰时欠预测率](docs/validation.png)

## 关键结果

2018 年 4–5 月验证期包含 **61 个预测日、13,812 笔订单、1,464 个小时和 366 个四小时块**。下表按同一行比较 WAPE，越低越好。不同粒度汇总时正负误差会相互抵消。

| 评价单位 | 统计基准 | LightGBM M6 | WAPE 降幅 |
|---|---:|---:|---:|
| 1 小时 | 8 周同期均值 35.30% | 31.86% | 3.44 个百分点 |
| 4 小时 | 上周同期 25.53% | 20.24% | 5.29 个百分点 |
| 4 小时按历史比例拆回小时 | 上周同期拆分 35.24% | 31.08% | 4.17 个百分点 |

- **排班粒度**。4 小时 M6 拆回小时后，相比小时直预测，WAPE 从 31.86% 降到 31.08%，峰时欠预测率却从 21.07% 升到 21.76%。需要进一步模拟排班成本和积压。
- **稳定性**。只看前 52 天，小时 M6 的 WAPE 为 29.87%，略高于八周均值的 29.53%。全期优势主要出现在 5 月下旬需求回落时。[分段对照](reports/ml/first52.csv)
- **调参**。Optuna 对每种粒度在训练期内做 5 折、30 组搜索。所选参数在验证期的 WAPE 为 35.30% 和 20.46%，均高于原版 M6。[实验代码](src/optimize.py) · [评分表](reports/optimization/scores.csv)
- **风险**。小时 Q50 的 WAPE 为 30.88%，峰时欠预测率为 25.20%。Q80 将峰时欠预测率降至 9.66%，同时总量高估 31.47%。尚未测算实际用工成本或履约收益。[分位数结果](reports/optimization/quantiles.csv)

WAPE 为绝对误差总和除以实际总量。峰时欠预测率为峰时正缺口之和除以峰时实际总量。高峰定义为单量严格超过训练期 P90，即每小时 15 单或每 4 小时 56 单。预测覆盖率表示实际量不超过预测值的窗口占比。

## 实验设计

1. [构建时间网格](src/prepare.py)。按原始下单时间计数，包含后来取消的订单。平台订单作为仓内任务量的代理信号。
2. [构建 29 项特征](src/features.py)。日历、历史滞后、同期统计与滚动窗口均以目标日前一天 16 时为界。昨日同期未结束时回退到上周同期。
3. [滚动回测](src/baselines.py)。[机器学习模型](src/ml.py)每日扩展训练集，只纳入已结束的标签，包括此前已结束的验证期数据。拆分时仅用预测块总量，按过去 8 周相同星期、相同时段的小时订单量加一平滑分配。
4. [解释与消融](src/opt_reference.py)。逐组删特征后重训，使用 TreeSHAP 解释逐窗预测。对比四个分位数，排序修正交叉，另行检查校准。

训练数据始于 2017-02-01，预热后首个目标日为 2017-03-30。验证期为 2018-04-01 至 05-31。**2018-06-01 至 08-28 留作独立测试**。全量时间网格已做完整性检查，本版未报告测试集预测成绩。

![两套参数的特征消融对照](reports/optimization/03_ablations.png)

删除日历特征后，两种粒度、两套参数的误差都上升。同期统计的 SHAP 值较大，但删组重训后其他特征能替代部分信息。[SHAP 图](reports/optimization/04_shap.png) · [消融表](reports/optimization/ablation.csv)

## 模块进度

| 模块 | 状态 |
|---|---|
| 数据质量、双粒度时间序列、探索分析及防泄漏测试 | 已完成 |
| M0–M3 统计基准、M4 岭回归、M5 随机森林、M6–M8 LightGBM | 已完成 |
| Optuna、特征消融、TreeSHAP、多分位数与校准检查 | 已完成 |
| 独立测试与预测方案冻结 | 计划中 |
| 有预算与班次约束的人力排班、积压仿真 | 仅有[模拟参数](configs/scenarios.json)，尚未求解 |
| Decision Agent、工具调用与策略评估 | 计划中 |

## 复现与数据来源

[环境与复现步骤](docs/reproduce.md) · [字段与时间边界](docs/contract.md) · [逐组评分](reports/ml/scores.csv) · [中文离线报告压缩包](https://github.com/norilee-ship-it/supply-chain-decision-agent/releases/download/v0.1.0/forecasting-reports-v0.1.0.zip)

数据来自 Olist 的 [Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)。见[来源与使用说明](DATA_NOTICE.md)。公开仓库不含原始订单、本地数据库和虚拟环境。
