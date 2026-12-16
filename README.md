# A-Share Quant System (Factor Mining + Dual Backtest)

面向 A 股的多因子量化研发框架：结合 **本地数据/精测** 与 **Google Colab GPU 训练**。

## 目录与依赖

| 路径 | 用途 |
| --- | --- |
| src/run_us_etf.py、src/factors/us_etf_strategy.py、src/backtest_vec/stateful_wfo.py | **美股 ETF 实验流程**：8 只核心美股 ETF 拉取、低换手/波动率控仓轮动、连续 WFO、消融与资金压测 |
| src/execution/ | **Alpaca Paper 执行层**：`alpaca_paper.py` 两阶段开盘调仓、`state_store.py` SQLite 幂等与恢复、`shadow_ledger.py` 分红影子账本 |
| src/dashboard/ | **只读量化大屏**：`loader.py` 分段指标加载器 + `app.py`（Streamlit + Plotly 交互看板） |
| src/run_etf.py、src/factors/etf_rotation.py、src/backtest_vec/wfo.py | **A 股场内 ETF 流程**：9 只核心场内 ETF 拉取、轮动策略与 WFO 样本外验证 |
| src/data_pipeline、src/backtest_event | 行情校验（`bars.py`）、ETF 拉取（`etf_fetcher.py` / `us_etf_fetcher.py`）、逐日账本（`engine.py` / `ledger.py`）与绩效报告（`metrics.py`） |
| src/run.py、src/backtest_vec/index.py | 单指数择时快速向量化实验 |
| src/run_stocks.py | 旧版个股动量回放实验入口 |
| configs、tests、.github/workflows | A/美股配置（`universe_us_etf.yaml` / `us_etf_settings.yaml` / `universe_etf.yaml`）、回归测试与 CI |
| src/models、notebooks | 预留的训练与 Colab 目录 |

本地回放只需 `requirements-local.txt`；拉取 A 股 ETF 需 `requirements-data.txt`；拉取美股 ETF、运行 Alpaca Paper 模拟盘与启动大屏分别需 `requirements-us.txt`、`requirements-paper.txt`、`requirements-dashboard.txt`。完整研究环境见 `requirements.txt`。架构和交易约束见 [AGENT.md](./AGENT.md)。

## 目前可运行的功能

推荐 Python 3.11+。在仓库根目录运行以下命令即可离线运行全套单元测试与 4 个演示入口：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests
python -m src.run_us_etf --demo --out data/us-etf-demo
python -m src.run_etf --demo --out data/etf-demo
python -m src.run --demo --out data/index-demo
```

### 可选实验流程 · 美股 ETF 轮动、Alpaca Paper 与只读大屏

面向小资金全自动闭环验证的美股大类 ETF 框架（`configs/universe_us_etf.yaml`：`SPY / QQQ / IWM / EFA` + `GLD / TLT / IEF / SHY`；`configs/us_etf_settings.yaml`：`lot_size=1`、2 位小数、0 印花税、0.1% 滑点），回测、连续 WFO 与 Paper 实盘共用 `src/factors/us_etf_strategy.py` 状态决策逻辑。

```bash
# 1) 安装可选依赖并拉取 2007 至今美股 ETF 日线（含 .meta.json 数据溯源）
python -m pip install -r requirements-us.txt -r requirements-paper.txt -r requirements-dashboard.txt
python -m src.run_us_etf --fetch --out data/us_etf_bars.parquet

# 2) 运行单因素消融、连续 WFO（保留 2024+ 未触碰留出区间）与小资金 ($500~$100k) 压测
python -m src.run_us_etf --input data/us_etf_bars.parquet --ablation --holdout-start 2024-01-01 --out data/us_ablation
python -m src.run_us_etf --input data/us_etf_bars.parquet --wfo --holdout-start 2024-01-01 --out data/us_wfo
python -m src.run_us_etf --input data/us_etf_bars.parquet --capital-stress --target-vol 0.12 --out data/us_cap

# 3) Alpaca Paper 两阶段执行（强制 ALPACA_PAPER=true，默认 dry-run，显式加 --submit 才提交模拟单）
export ALPACA_PAPER=true
export ALPACA_API_KEY=...
export ALPACA_SECRET_KEY=...
python -m src.run_us_etf --paper-plan --bars data/us_etf_bars.parquet --paper-dir data/paper
python -m src.run_us_etf --paper-execute --paper-dir data/paper           # 先演练，确认无误再加 --submit
python -m src.run_us_etf --paper-reconcile --paper-dir data/paper         # 日终更新 Paper 与影子账本快照

# 4) 启动只读量化大屏（Asia/Taipei 展示时区，严格隔离无交易权限）
streamlit run src/dashboard/app.py
```

- 美股模拟盘采用 SQLite 写前状态机（`data/paper/paper_state.sqlite`）与进程锁防止重复下单；网络超时标为 `UNKNOWN` 并在下次通过 `client_order_id` 向券商恢复状态前暂停发新单。
- 因 Alpaca Paper 不模拟现金分红，`shadow_ledger.py` 独立维护含企业行为的影子净值曲线，且绝不将影子分红计入券商可用购买力。
- 大屏严格分段统计历史 WFO、留出区间（Holdout）与 Paper/Shadow 实盘表现，禁止跨段拼接计算统一夏普或年化收益。

### 可选实验流程 · 场内 ETF 核心池轮动与 WFO

面向中小资金的 A 股场内 ETF 量化（`configs/universe_etf.yaml` 默认包含沪深300、中证500、中证1000、创业板、科创50、红利 + 黄金、国债、十年国债共 9 只高流动性 ETF），按 **0.001 元（3 位小数）** 报价、**免印花税（`sell_tax=0`）**、100 股整数倍按权重下单，T 日收盘决策，下一交易日开盘模拟调仓。

```bash
# 1) 安装数据依赖并拉取真实 ETF 日线（存入 data/，不提交 Git）
python -m pip install -r requirements-data.txt
python -m src.run_etf --fetch --out data/etf_bars.parquet

# 2) 运行轮动基线回测（默认 20 日动量 + 20 日均线过滤 + 5 日调仓，输出对比沪深300基准）
python -m src.run_etf --input data/etf_bars.parquet --out data/etf_baseline

# 3) 运行 Walk-Forward Optimization (WFO) 滚动样本外拼接验证
python -m src.run_etf --input data/etf_bars.parquet --wfo --out data/etf_wfo
```

- 默认入口仍为单指数。ETF 使用独立命令和费用配置。固定 ETF 池不代表历史全市场，存在选择偏差。
- ETF 行情由 AKShare 获取，分红和份额变化从新浪 hfq.js 的累计字段计算。旧版 Parquet 如有复权变化，需重新下载或补齐每原份现金 cash_dividend（默认 0）和新旧份额比 split_ratio（默认 1）。分红按除息日到账、零碎份额按开盘价折现，属于模拟假设。限价由配置估算，数据不符时需核查。配置中 no_quote_dates 列出的 3 个历史缺报价日按前收盘估值并禁止成交，标记 no_quote，仅在上市区间内且原始行情缺失时使用。其他持仓缺行情会停止。新浪零成交量但价格有波动时，额外核对腾讯同日开收盘价及成交记录，确认成交后将缺失的量额留空，核对失败则停止。510500 的 2022 年 8 月折算依据行情切换日覆盖为 8 月 29 日。
- WFO 先在训练区间选参，再拼接样本外决策并连续撮合。首次决策在首个训练窗口末日收盘，后续按交易日等间隔决策，跨窗口保留仓位，默认拒单等下次调仓再评估。prior_equity 与 prior_date 用于计入首日收益。基准为配置的 ETF，日期不齐时不计算超额收益。

#### ETF 回放边界

- 基线与 WFO 均支持 `--retry-rejected`。启用后，停牌或涨跌停受阻的目标按原权重在后续开盘重新计算股数。卖出受阻导致资金不足的买单也会等待。已完成的目标不重复调仓，目标达成、方向翻转或新调仓信号出现即撤销旧目标。单纯现金不足不持续追单。metrics.json 记录开关和调仓周期。
- 提供 adj_factor 时，按每个标的相邻两日校验。预期因子比值为 `split_ratio × 前收盘价 / (前收盘价 − cash_dividend)`，相对误差容限为 1e-6。窗口首行不校验前日比值。旧缓存如有因子变动但缺少对应事件，建议重新拉取到新路径并保留原数据。
- WFO 训练按卡玛、夏普和累计收益依次排序。零回撤时，正收益的卡玛按正无穷排序，持平按 0 排序，报告中的未定义值仍为空。极小的无回撤收益也可能优先，应检查入选窗口的实际收益。
- 数据拉取沿用本机代理设置。若需要直连，请在单次命令的 NO_PROXY 中指定实际数据域名，程序不改写全局代理。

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
- 个股流程尚未接入行情下载、GPU 训练、WFO 或第三方撮合引擎。示例没有样本外验证，不能据此评价策略收益。

## 规划中的完整工作流
1. **数据层（本地）**：AKShare/BaoStock 拉取日线数据（保留后复权与不复权价、涨跌停及停牌标记），存储为 Parquet 并同步至 Google Drive。
2. **因子与模型层（Colab GPU）**：批量生成量价因子 -> RankIC 预筛 -> LightGBM/CatBoost 滚动训练预测未来收益。
3. **快筛与寻优层（Colab）**：VectorBT + Optuna 执行滚动前向验证（WFO），严防过拟合。
4. **事件精测层（本地）**：Hikyuu / VN.PY 模拟 T+1、涨跌停排队、印花税与滑点。

> 开发者与 AI 助手请先阅读根目录下的 [`AGENT.md`](./AGENT.md)。
