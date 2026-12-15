# AGENT.md — A 股多因子量化系统开发规范

## 1. 项目定位与架构
本项目是一个面向 **中国 A 股市场** 的自动化量化研发系统，核心链路为：
`本地数据清洗 (Parquet/DuckDB)` -> `Colab GPU 因子挖掘与模型训练` -> `向量化快筛与 WFO 参数寻优 (VectorBT + Optuna)` -> `本地事件驱动精测 (Hikyuu / VN.PY)`。

### 目录结构规范
- `configs/`：全局配置（股票池、手续费、WFO 窗口切分、Drive 同步路径）
- `data/`：本地 Parquet 数据缓存（**严禁提交至 Git**）
- `src/data_pipeline/`：AKShare / BaoStock 数据拉取、清洗与复权处理
- `src/factors/`：因子计算（Polars/NumPy 向量化）、RankIC/ICIR 评估与相关性去重
- `src/models/`：LightGBM / CatBoost / 遗传规划模型定义与滚动训练逻辑
- `src/backtest_vec/`：VectorBT 向量化回测与 Optuna 滚动前向优化（WFO）
- `src/backtest_event/`：A 股事件驱动精测（Hikyuu/VN.PY 适配层）
- `notebooks/`：专供 Google Colab (L4/A100 GPU) 运行的训练与寻优 Notebook

## 2. 算力与环境分工（严禁混淆）
- **本地环境 (CPU)**：负责数据拉取、DuckDB 查询、事件驱动精测、实盘信号生成。
- **Google Colab (GPU)**：仅负责高算力任务（因子挖掘、模型训练、大规模 WFO 寻优）。
- **数据同步**：本地与 Colab 之间通过 Google Drive 同步 Parquet 文件和模型权重，代码通过 GitHub 同步。

## 3. A 股量化铁律（AI 生成代码必须严格遵守）

### 3.1 严防未来函数 (No Look-Ahead Bias)
- 任何特征缩放（StandardScaler / Rank / Z-Score）必须在**横截面（单日全市场）**或**严格的历史滚动窗口**内进行，严禁使用全样本统计量。
- 信号对齐规则：T 日收盘后生成的信号，**最早只能在 T+1 日开盘价或 VWAP 执行**，禁止使用 T 日收盘价成交。

### 3.2 双价格体系
- **后复权价 (`hfq`)**：仅用于计算技术指标、量价因子和真实收益率。
- **不复权价 (`raw`)**：用于事件驱动回测中的真实成交股数计算和涨跌停判定。

### 3.3 A 股真实交易约束（事件驱动层必须强制开启）
- **T+1 制度**：当日买入仓位锁定，次日方可卖出。
- **涨跌停限制**：主板 10%、创业板/科创板 20%、ST 股 5%。一字涨停禁止买入，一字跌停禁止卖出。
- **交易成本**：默认双边佣金万 1.5（最低 5 元）、卖出单边印花税 0.05%、滑点至少 0.1%。
- **最小交易单位**：买入必须为 100 股（1 手）整数倍。
- **防幸存者偏差**：回测池必须包含已退市股票及历史 ST 状态标记。

### 3.4 防过拟合规范
- 严禁在全历史区间上直接做网格搜索。
- 所有参数优化必须走 **Walk-Forward Optimization (WFO)**，仅以**样本外（OOS）拼接曲线**的夏普比率、卡玛比率和最大回撤作为策略验收标准。

## 4. 编码与性能规范
- Python 3.10+，核心函数必须包含 Type Hints。
- 数据处理优先使用 **Polars / DuckDB / NumPy**，避免在 K 线和股票维度上写低效的 Pandas `iterrows()` 循环。
- 所有中间结果统一使用 **Parquet** 格式存储，不使用 CSV。
