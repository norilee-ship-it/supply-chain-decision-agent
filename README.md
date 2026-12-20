# 供应链智能决策助手 | 第一阶段

独立项目。当前只构建需求时间网格、决策日历和模拟配置。没有预测结果或真实人效数据。

## 复现

Windows PowerShell 在项目根目录运行。首次使用先执行前三行；已有环境只需最后两行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
New-Item -ItemType Directory -Force data/raw
.\.venv\Scripts\python.exe -m src.prepare
.\.venv\Scripts\python.exe -m pytest -q
```

在执行 prepare 前将 [Olist 原始数据集](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 中的 olist_orders_dataset.csv 放入 data/raw，保留原始字节。E 盘本地副本已就绪。原始与衍生数据遵循 CC BY-NC-SA 4.0。脚本检查 SHA-256 后按时间聚合。重跑只重建派生表与统计。使用 DBeaver 时先释放写连接。

- [阶段报告](reports/phase1.md)
- [字段及参数说明](docs/contract.md)
- [模拟情景](configs/scenarios.json)
- [测试](tests/test_data.py)

