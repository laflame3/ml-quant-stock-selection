"""
Backtrader 策略模块
"""

import backtrader as bt
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MLStrategy(bt.Strategy):
    """
    机器学习选股策略

    使用训练好的模型进行股票选择
    """

    params = (
        ("model_path", None),
        ("model_type", "xgboost"),  # rf, xgboost, lstm, transformer
        ("top_n", 10),  # 每次选择前 N 只股票
        ("rebalance_freq", 20),  # 调仓频率（交易日）
        ("position_size", 0.1),  # 单个持仓比例
    )

    def __init__(self):
        self.model = None
        self.factor_columns = None
        self.rebalance_days = 0

        # 加载模型
        self._load_model()

        # 累计收益
        self.returns = []

    def _load_model(self):
        """加载训练好的模型"""
        model_path = Path(self.p.model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        if self.p.model_type in ["rf", "xgboost"]:
            self.model = joblib.load(model_path)
            logger.info(f"Loaded {self.p.model_type} model from {model_path}")
        elif self.p.model_type in ["lstm", "transformer"]:
            # PyTorch 模型加载逻辑
            import torch
            checkpoint = torch.load(model_path, map_location="cpu")
            # TODO: 根据模型类型创建并加载
            logger.info(f"Loaded {self.p.model_type} model from {model_path}")
        else:
            raise ValueError(f"Unknown model type: {self.p.model_type}")

    def next(self):
        """
        每个交易日调用

        逻辑：
        1. 每隔 rebalance_freq 天进行一次调仓
        2. 计算所有股票的因子值
        3. 使用模型预测
        4. 选择预测值最高的 top_n 只股票
        5. 调整持仓
        """

        self.rebalance_days += 1

        if self.rebalance_days < self.p.rebalance_freq:
            return

        # 重置计数器
        self.rebalance_days = 0

        logger.info(f"Rebalancing at {self.data.datetime.date()}")

        # 获取所有股票的当前因子值
        predictions = self._get_predictions()

        if predictions is None or len(predictions) == 0:
            return

        # 选择前 N 只股票
        top_stocks = predictions.head(self.p.top_n)

        # 调仓
        self._rebalance(top_stocks)

    def _get_predictions(self) -> pd.DataFrame:
        """
        获取所有股票的预测值

        Returns:
            DataFrame with columns: stock_id, prediction
        """
        predictions = []

        # 遍历所有数据（这里简化处理，实际需要根据具体数据结构）
        # TODO: 实现从数据流中获取因子值

        return pd.DataFrame(predictions)

    def _rebalance(self, top_stocks: pd.DataFrame):
        """
        调仓逻辑

        Args:
            top_stocks: 选中的股票
        """
        # 平掉不在 top_stocks 中的仓位
        for data in self.datas:
            # TODO: 实现具体的调仓逻辑
            pass

        # 买入选中的股票
        for _, row in top_stocks.iterrows():
            stock_id = row["stock_id"]

            # 计算目标持仓
            target_value = self.broker.getvalue() * self.p.position_size

            # 下单
            # TODO: 实现具体的下单逻辑

            logger.info(f"Buy {stock_id}, value: {target_value:.2f}")

    def stop(self):
        """策略结束时调用"""
        final_value = self.broker.getvalue()
        logger.info(f"Final Portfolio Value: {final_value:.2f}")


class MLBacktester:
    """回测器"""

    def __init__(self, initial_cash: float = 1000000, commission: float = 0.001):
        self.cerebro = bt.Cerebro()
        self.cerebro.broker.setcash(initial_cash)
        self.cerebro.broker.setcommission(commission=commission)

        logger.info(f"Backtester initialized with cash: {initial_cash}, commission: {commission}")

    def add_data(self, data_feed):
        """添加数据"""
        self.cerebro.adddata(data_feed)

    def add_strategy(self, strategy_class, **kwargs):
        """添加策略"""
        self.cerebro.addstrategy(strategy_class, **kwargs)

    def add_analyzer(self, analyzer_class, **kwargs):
        """添加分析器"""
        self.cerebro.addanalyzer(analyzer_class, **kwargs)

    def run(self) -> dict:
        """运行回测"""
        logger.info("Running backtest...")

        # 添加常用分析器
        self.cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
        self.cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        self.cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
        self.cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

        # 运行
        results = self.cerebro.run()

        # 提取结果
        strategy = results[0]
        metrics = {
            "final_value": self.cerebro.broker.getvalue(),
            "sharpe": strategy.analyzers.sharpe.get_analysis().get("sharperatio", None),
            "max_drawdown": strategy.analyzers.drawdown.get_analysis()["max"]["drawdown"],
            "total_return": (self.cerebro.broker.getvalue() / self.cerebro.broker.startingcash - 1) * 100,
            "total_trades": strategy.analyzers.trades.get_analysis().get("total", {}).get("total", 0)
        }

        return metrics

    def plot(self, save_path: str = None):
        """绘制回测结果"""
        import matplotlib.pyplot as plt

        fig = self.cerebro.plot(style="candlestick", barup="red", bardown="green")

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved plot to {save_path}")

        return fig


if __name__ == "__main__":
    # 使用示例
    backtester = MLBacktester(initial_cash=1000000, commission=0.001)

    # TODO: 添加数据和策略
    # backtester.add_data(...)
    # backtester.add_strategy(MLStrategy, model_path="models/xgb_model.pkl", model_type="xgboost")

    # metrics = backtester.run()
    # print(metrics)
    print("Backtester initialized")