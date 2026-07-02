"""
Random Forest 模型
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class RandomForestModel:
    """Random Forest 选股模型"""

    def __init__(
        self,
        model_type: str = "classifier",  # classifier 或 regressor
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_split: int = 10,
        random_state: int = 42,
        save_dir: str = "models"
    ):
        self.model_type = model_type
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        if model_type == "classifier":
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state,
                n_jobs=-1
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state,
                n_jobs=-1
            )

    def prepare_data(
        self,
        factors: pd.DataFrame,
        returns: pd.Series,
        lookback: int = 20,
        test_size: float = 0.2
    ):
        """
        准备训练数据

        Args:
            factors: 因子数据
            returns: 未来收益率
            lookback: 回看窗口
            test_size: 测试集比例

        Returns:
            X_train, X_test, y_train, y_test
        """
        # 对齐数据
        aligned_data = pd.concat([factors, returns.rename("target")], axis=1).dropna()

        # 如果是分类问题，将收益率转换为三分类
        if self.model_type == "classifier":
            # 上涨 > 2% 为 1，下跌 < -2% 为 -1，其他为 0
            aligned_data["target"] = pd.cut(
                aligned_data["target"],
                bins=[-np.inf, -0.02, 0.02, np.inf],
                labels=[0, 1, 2]  # 0: 跌, 1: 平, 2: 涨
            )

        # 分割训练集和测试集（时间序列）
        split_idx = int(len(aligned_data) * (1 - test_size))
        train_data = aligned_data.iloc[:split_idx]
        test_data = aligned_data.iloc[split_idx:]

        X_train = train_data.drop(columns=["target"])
        X_test = test_data.drop(columns=["target"])
        y_train = train_data["target"]
        y_test = test_data["target"]

        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        eval_set: tuple = None
    ):
        """
        训练模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            eval_set: 验证集 (X_val, y_val)
        """
        logger.info("Training Random Forest model...")

        self.model.fit(X_train, y_train)

        if eval_set is not None:
            X_val, y_val = eval_set
            y_pred = self.model.predict(X_val)

            if self.model_type == "classifier":
                accuracy = accuracy_score(y_val, y_pred)
                logger.info(f"Validation Accuracy: {accuracy:.4f}")
            else:
                # 计算信息系数 IC
                ic = np.corrcoef(y_pred, y_val)[0, 1]
                logger.info(f"Validation IC: {ic:.4f}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测

        Args:
            X: 特征

        Returns:
            预测结果
        """
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率（仅分类模型）

        Args:
            X: 特征

        Returns:
            预测概率
        """
        if self.model_type == "classifier":
            return self.model.predict_proba(X)
        else:
            raise ValueError("predict_proba only available for classifier")

    def feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        获取特征重要性

        Args:
            feature_names: 特征名称列表

        Returns:
            特征重要性 DataFrame
        """
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

        return importance_df

    def save(self, filename: str):
        """保存模型"""
        filepath = self.save_dir / filename
        joblib.dump(self.model, filepath)
        logger.info(f"Saved model to {filepath}")

    def load(self, filename: str):
        """加载模型"""
        filepath = self.save_dir / filename
        self.model = joblib.load(filepath)
        logger.info(f"Loaded model from {filepath}")


if __name__ == "__main__":
    # 使用示例
    model = RandomForestModel(
        model_type="classifier",
        n_estimators=200,
        max_depth=15
    )

    # TODO: 加载数据并训练
    print("Random Forest model initialized")