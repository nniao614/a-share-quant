# A-Share Quant System (Factor Mining + Dual Backtest)

面向 A 股的多因子量化研发框架：结合 **本地数据/精测** 与 **Google Colab GPU 训练**。

## 目录与依赖

| 路径 | 用途 |
| --- | --- |
| src/run.py、src/backtest_vec/index.py | 默认指数回测与绩效统计 |
| src/data_pipeline、src/factors、src/backtest_event | 行情校验、示例因子、开盘撮合 |
| configs、tests、.github/workflows | 交易参数、回归测试、持续集成 |
| src/models、notebooks | 预留的训练与 Colab 目录 |

本地回放只需 requirements-local.txt。requirements.txt 包含本地依赖和规划中的研究工具，完整研究环境尚未验证。架构和交易约束见 [AGENT.md](./AGENT.md)。

## 目前可运行的功能

本地日线回放原型，推荐 Python 3.12。在仓库根目录运行以下命令，无需联网下载行情、配置密钥或安装 GPU 依赖。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests
python -m src.run --demo --out data/index-demo
```

### 当前默认流程 · 单指数择时

使用任意一条指数日线，无需指定个股。每个 Parquet 文件只放一个指数，必需列为 date（Date）、open、close（正数点位）。请自行核实交易日是否连续、开收盘是否同口径。按日期排序，拒绝重复日期、空值、混合代码及带个股标记的数据。至少需要 window + 2 行。

```bash
python -m src.run --input data/index.parquet --out data/result --window 20 --cost-bps 10
```

- 用当日收盘相对于 20 个交易日前的涨幅生成信号，正值满仓，否则空仓。下一行开盘调仓。调整前仓位承担隔夜涨跌，新仓位承担日内涨跌。期末按收盘估值，不强行退出。
- 指数点位仅用于模拟敞口，不涉及真实成交、股数、复权或个股税费。单边成本默认 0，示例按每次切换扣净值的 10 个基点。现金收益和无风险利率设为 0。
- equity.parquet 记录收盘信号 target、开盘后权重 weight、换手 turnover、日收益 net_return、策略净值 nav、基准 benchmark 和回撤 drawdown。基准从首日收盘归一，策略预热期持有现金，两者均计入全期统计。
- metrics.parquet 给出累计收益、几何年化、夏普、最大回撤、卡玛及累计换手（一次全进全出为 2）。按首尾间的收益期数年化，--sessions 默认 252。波动为零或无回撤时相应比率留空。仅供流程检查，不作为样本外验收结果。

### 旧版个股回放（独立实验入口）

原 src.run 的个股参数移至 src.run_stocks。当前指数流程不调用这一模块。

```bash
python -m src.run_stocks --demo --out data/demo
python -m src.run_stocks --input data/demo/signals.parquet --out data/replay --window 5 --top 2
```

最后一条命令用示例中的行情列重新生成信号。每次指定一个新输出目录，避免覆盖已有结果。示例是两只虚构股票的 15 日数据，默认参数产生 3 笔成交，仅用于检查流程。

| 输出文件 | 用途 |
| --- | --- |
| signals.parquet | 行情、收盘动量 score 与目标股数 target |
| orders.parquet | 开盘委托，delta 为有符号委托股数。filled 成交，cash 资金不足，unavailable 停牌或退市，limit 触及限价。拒单无成交价且不扣费 |
| equity.parquet | 每日收盘现金 cash 和含持仓市值的总资产 equity，单位元，期末不强平 |

#### 个股自备行情

把上面 --input 的路径换成自己的 Parquet 文件，额外列会忽略。

| 列 | 类型与含义 |
| --- | --- |
| date, symbol | Date 交易日、String 唯一证券代码 |
| open, close | 数值，未复权开盘与收盘价 |
| hfq_close | 数值，高精度后复权收盘价 |
| upper, lower | 数值，按历史日期与证券实际适用的未复权涨跌停价，暂不支持无限价日 |
| suspended, is_st, delisted | Boolean，当日停牌、历史 ST、已退市标记 |

原始价格与限价必须按分报价，允许至多 0.0005 元的浮点误差，校验后统一保留两位小数。后复权价保留原精度。证券代码不可带首尾空格。

仅支持固定股票池，每日每股一行。停牌须保留行并提供有效估值和上下界，已退市标记持续为真。数据提供方需核实交易日历和历史股票池，包含后来退市的股票。校验只能发现面板内部缺行，无法发现全市场整日缺失、遗漏证券或错误的历史状态。

#### 个股回放假设和边界

- 示例用当日后复权收盘价相对 window 个交易日前的涨幅排序，排除停牌、ST 和退市股。正动量前 top 名各持 100 股，其余目标为零，同分按代码排序。自定义策略可调用 src.backtest_event.engine.replay 并提供整数 target 列。
- 次日开盘先卖后买，同方向按代码顺序，每股每天最多一笔净交易。开盘涨停不买、跌停不卖。整笔成交或拒绝，下一日只看最新目标。未模拟排队、成交量或部分成交。
- configs/settings.yaml 使用项目约定的固定费率。滑点按开盘价计算并限制在限价内，模拟成交均价可有小数分，成交金额及各项费用四舍五入到分。跨费率变更区间需另行处理。
- 持仓期间若退市或后复权价与原价之比的相对变动超过 0.000001，回放会报错，避免遗漏权益结算。低精度复权价可能误触发。暂未实现分红送转和退市结算。
- 尚未接入行情下载、GPU 训练、WFO 或第三方撮合引擎。示例没有样本外验证，不能据此评价策略收益。

## 规划中的完整工作流
1. **数据层（本地）**：AKShare/BaoStock 拉取日线数据（保留后复权与不复权价、涨跌停及停牌标记），存储为 Parquet 并同步至 Google Drive。
2. **因子与模型层（Colab GPU）**：批量生成量价因子 -> RankIC 预筛 -> LightGBM/CatBoost 滚动训练预测未来收益。
3. **快筛与寻优层（Colab）**：VectorBT + Optuna 执行滚动前向验证（WFO），严防过拟合。
4. **事件精测层（本地）**：Hikyuu / VN.PY 模拟 T+1、涨跌停排队、印花税与滑点。

> 开发者与 AI 助手请先阅读根目录下的 [`AGENT.md`](./AGENT.md)。
