# Reproduce through stage 3.2 · 复现实验

Tested on Windows, Python 3.13, PowerShell and Microsoft YaHei for Chinese plots. Run at the repository root. The scripts use relative paths. Model fitting runs locally on CPU with up to six workers.

以下命令在仓库根目录执行。中文图表使用微软雅黑。模型训练在本机 CPU 上运行，最多使用 6 个并行进程。

## Setup · 环境

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-lock.txt
New-Item -ItemType Directory -Force data/raw
```

Download [Olist's dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), extract only `olist_orders_dataset.csv` to `data/raw/` and keep the original bytes. The loader verifies SHA-256 and 99,441 distinct orders. Do not re-save the CSV through Excel.

从上述来源下载并解压订单表，保留原始字节。若指纹不符，请检查数据版本和文件换行。原始表有 99,441 笔订单，分析时间窗内有 98,273 笔。

```text
8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf
```

## Run in order · 顺序执行

```powershell
$steps = @(
    "prepare", "eda", "features",
    "baselines", "baseline_report",
    "ml", "ml_scores", "ml_report",
    "optimize", "opt_reference", "opt_scores", "opt_report",
    "holdout", "holdout_scores", "holdout_report",
    "staffing", "staffing_charts"
)
foreach ($step in $steps) {
    & $py -m "src.$step"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
}
& $py -m pytest -q
& $py -m src.validation_plot
```

The full suite requires the generated datasets and predictions. The release was checked with 49 tests. The first run rebuilds local outputs, including selected summary tables in Git. Library, font and hardware differences can affect timing, plots and numerical rounding. Report narratives refer to this fixed snapshot. Training and validation are chronological. Keep the committed protocol. Do not rerun freeze_holdout.

完整测试依赖前序产物，先运行建表与预测步骤。运行会重建部分已提交的汇总表，环境变化可能影响图形与浮点舍入。报告文字对应本版数据。保留已提交的冻结配置，请勿重新运行 freeze_holdout。详见[独立测试](holdout.md)与[排班回放](staffing.md)。

## Inspect · 查看结果

- `reports/{eda,features,baselines,ml,optimization}/report.html` — five offline reports / 五份离线报告
- `reports/ml/scores.csv` — baselines, ML models and hourly allocation / 多模型分组指标
- `reports/optimization/ablation.csv` — WAPE change after removing one group / 删组差值
- `reports/optimization/quantiles.csv` — Q for raw quantiles and R for sorted predictions / 原始及排序后的分位数
- `reports/optimization/best_*h.json` — training-only Optuna winners / 内部搜索所选参数

To redraw the README chart without raw orders, install the dependencies and run only `& $py -m src.validation_plot`. It reads the checked-in summaries. 无原始订单时，可只运行该命令重绘首页图。
