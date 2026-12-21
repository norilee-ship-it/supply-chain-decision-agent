2.6 独立测试及人力排班输入｜olist-2.6-v1
打开 reports/holdout/report.html，六张图表已内嵌。
只将 data/staffing/demand_hourly.csv 传给排班模块。按 as_of 筛选当次 24 行，按 start 升序，默认 primary。备选列互斥，不得相加。block_M6 为重复值。保留小数。字段见 reports/holdout/field_dictionary.csv。
真实量仅供事后回放，位于 reports/holdout/actual_1h.csv。模型与输入冻结协议见 configs/holdout_v1.json。不要重新运行 freeze_holdout，已保留原冻结清单。
Windows PowerShell，Python 3.13，微软雅黑，解压到独立目录，激活虚拟环境后依次运行

```powershell
python -m pip install -r requirements-lock.txt
python -m src.holdout
python -m src.holdout_scores
python -m src.holdout_report
python -m pytest -q tests/test_holdout.py
```

本阶段包含 6 项专项测试。运行会重新生成派生输出。沿用冻结文件和原聚合数据，报告文字对应固定快照。排班结果见阶段 3.2，成本仅为模拟值。数据授权见 DATA_NOTICE.md。