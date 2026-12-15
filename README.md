# A-Share Quant System (Factor Mining + Dual Backtest)

面向 A 股的多因子量化研发框架：结合 **本地数据/精测** 与 **Google Colab GPU 训练**。

## 核心工作流
1. **数据层（本地）**：AKShare/BaoStock 拉取日线数据（保留后复权与不复权价、涨跌停及停牌标记），存储为 Parquet 并同步至 Google Drive。
2. **因子与模型层（Colab GPU）**：批量生成量价因子 -> RankIC 预筛 -> LightGBM/CatBoost 滚动训练预测未来收益。
3. **快筛与寻优层（Colab）**：VectorBT + Optuna 执行滚动前向验证（WFO），严防过拟合。
4. **事件精测层（本地）**：Hikyuu / VN.PY 模拟 T+1、涨跌停排队、印花税与滑点。

> 开发者与 AI 助手请先阅读根目录下的 [`AGENT.md`](./AGENT.md)。
