"""
因子计算模块
构建动量、价值、质量、技术因子
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class FactorCalculator:
    """因子计算器"""

    def __init__(self, data_dir: str = "data/raw", output_dir: str = "data/factors"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def calculate_momentum_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        动量因子

        Returns:
            因子 DataFrame
        """
        factors = pd.DataFrame()

        # N 日收益率
        for n in [5, 10, 20, 60, 120]:
            factors[f"momentum_{n}d"] = df.groupby("stock_id")["close"].pct_change(n)

        # 动量加速度
        factors["momentum_acceleration"] = (
            df.groupby("stock_id")["close"].pct_change(10) -
            df.groupby("stock_id")["close"].pct_change(60)
        )

        # RSI (相对强弱指标)
        factors["rsi_14"] = df.groupby("stock_id").apply(
            lambda x: self._calculate_rsi(x["close"], 14)
        ).reset_index(level=0, drop=True)

        logger.info("Calculated momentum factors")
        return factors

    def calculate_value_factors(self, df: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
        """
        价值因子

        Args:
            df: 价格数据
            fundamentals: 财务数据

        Returns:
            因子 DataFrame
        """
        factors = pd.DataFrame()

        # 市盈率、市净率、市销率
        # TODO: 从基本面数据中计算

        logger.info("Calculated value factors")
        return factors

    def calculate_quality_factors(self, df: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
        """
        质量因子

        Args:
            df: 价格数据
            fundamentals: 财务数据

        Returns:
            因子 DataFrame
        """
        factors = pd.DataFrame()

        # ROE, ROA, 营收增长率等
        # TODO: 从基本面数据中计算

        logger.info("Calculated quality factors")
        return factors

    def calculate_technical_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        技术因子

        Returns:
            因子 DataFrame
        """
        factors = pd.DataFrame()

        # 波动率
        for n in [5, 20, 60]:
            factors[f"volatility_{n}d"] = df.groupby("stock_id")["close"].pct_change().rolling(n).std()

        # 换手率
        factors["turnover_5d_avg"] = df.groupby("stock_id")["volume"].rolling(5).mean() / \
                                    df.groupby("stock_id")["volume"].rolling(20).mean()

        # 量价背离
        factors["volume_price_divergence"] = (
            df.groupby("stock_id")["close"].pct_change(5) *
            df.groupby("stock_id")["volume"].pct_change(5)
        )

        logger.info("Calculated technical factors")
        return factors

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """计算 RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def calculate_all_factors(
        self,
        price_data: pd.DataFrame,
        fundamental_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        计算所有因子

        Args:
            price_data: 价格数据
            fundamental_data: 基本面数据（可选）

        Returns:
            合并后的因子 DataFrame
        """
        all_factors = []

        # 动量因子
        momentum = self.calculate_momentum_factors(price_data)
        all_factors.append(momentum)

        # 技术因子
        technical = self.calculate_technical_factors(price_data)
        all_factors.append(technical)

        # 价值和质量因子（如果有基本面数据）
        if fundamental_data is not None:
            value = self.calculate_value_factors(price_data, fundamental_data)
            quality = self.calculate_quality_factors(price_data, fundamental_data)
            all_factors.extend([value, quality])

        # 合并所有因子
        factors_df = pd.concat(all_factors, axis=1)

        logger.info(f"Total factors calculated: {factors_df.shape[1]}")
        return factors_df

    def save_factors(self, df: pd.DataFrame, filename: str):
        """保存因子数据"""
        filepath = self.output_dir / filename
        df.to_parquet(filepath, index=True)
        logger.info(f"Saved factors to {filepath}")


if __name__ == "__main__":
    # 使用示例
    from data_loader import DataLoader

    loader = DataLoader()
    calculator = FactorCalculator()

    # 加载数据
    price_data = loader.load_cached_data("stock_data.parquet")

    if price_data is not None:
        # 计算因子
        factors = calculator.calculate_all_factors(price_data)
        calculator.save_factors(factors, "all_factors.parquet")