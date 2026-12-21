# 第一阶段数据字典

## demand_1h / demand_4h

两张表每行一个时间箱，start 是唯一键。CSV 和 data/phase1.duckdb 中表名相同。源时间无时区，不进行时区推断。

|字段|定义|决策时能否使用|
|---|---|---|
|start、end|含起点不含终点，按零点对齐|可提前构造|
|as_of|目标自然日前一日 16 时|每个目标日唯一|
|split|train、validation、test 按目标日划分|仅用于切分|
|warmup|截点前历史未满 8 周|只作历史输入，不能作训练目标|
|orders|order_purchase_timestamp 按箱计数，不过滤最终状态|主标签；历史特征只读 end ≤ as_of 的箱|
|approvals|order_approved_at 独立取窗计数，缺失时不计|对照标签，不能当作当时已知的下一步结果|
|orders_empty、approvals_empty|对应事件数为零|只检查历史完整时间箱|
|orders_day_gap、approvals_day_gap|对应事件整日均为零|审计专用，禁止作为当天输入|

## forecast_calendar

每个目标日一行。start 为当日零点，target_end 为次日零点。history_end 是历史排他上界，与 as_of 相同。ready 等于 warmup 的反值，仅表示历史长度足够。训练还须满足标签在拟合时已经完整可见。

## shift_coverage 与 configs/scenarios.json

所有仓内数据均为假设。shift_id 和 hour 组成唯一键，kind 为 regular 或 temp，active 为该小时是否在岗。shift_cost 是整班费用，在小时行中重复，须按班次去重计费。5 个正式班分别 0/4/8/12/16 时开始，跨度 8 小时，第 5 小时休息；临时班另有 20 时起班，共 6 种，连续工作 4 小时。

基准每人每有效小时 5 单，正式与临时日人次上限 6 和 4，班费 80 和 64，预算 640。成本为抽象单位。每积压一单一小时罚 2，每日期末每单附加 8。服务目标为模拟任务 4 小时完成率 95%，不同于消费者准时签收率。

情景在 base 上覆盖。temp_cost 覆盖临时班整班价格；peak_hours 是人为设定的 10–17 时起始小时，peak_factor 仅乘这些小时的人效。demand_factor 只应用一次。历史表不应用任何情景调整。阶段 3.2 已回放 base 情景，其他场景待比较。
