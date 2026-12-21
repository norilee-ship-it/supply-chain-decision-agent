# 3.2 仓库排班历史模拟

在 Python 3.13 的项目虚拟环境下执行以下命令。解压版需先用 python -m pip install -r requirements-lock.txt 安装依赖。绘图采用微软雅黑。

    python -m src.staffing
    python -m src.staffing_charts
    python -m pytest -q tests/test_staffing.py

请先阅读 reports 下的 Word 报告。reports/staffing/schedule.csv 为日计划，班次后两位为起始小时，人次为非负整数。summary.csv 包含尾班成本。audit_daily、audit_hourly 和 fifo 含事后信息，禁止送入决策函数。运行会刷新 CSV 和 PNG，Word 是本次快照。时长及并列最优解可能随求解器版本变化。上游只保留本阶段需要的冻结文件、聚合数据和结果，不需重新训练测试期模型。保留文件原始换行以通过输入校验。数据来源和使用条件见 DATA_NOTICE.md。排班、产能和费用均为模拟值。
