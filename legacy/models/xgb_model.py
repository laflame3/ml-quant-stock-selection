"""
XGBoost 模型
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class XGBoostModel:
    """XGBoost 选股模型"""

    def __init__(
        self,
        model_type: str = "classifier",
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        save_dir: str = "models"
    ):
        self.model_type = model_type
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": -1
        }

        if model_type == "classifier":
            params["objective"] = "multi:softprob"
            params["num_class"] = 3  # 三分类
            params["eval_metric"] = "mlogloss"
        else:
            params["objective"] = "reg:squarederror"
            params["eval_metric"] = "rmse"

        self.params = params

        if model_type == "classifier":
            self.model = xgb.XGBClassifier(**params)
        else:
            self.model = xgb.XGBRegressor(**params)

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
            aligned_data["target"] = pd.cut(
                aligned_data["target"],
                bins=[-np.inf, -0.02, 0.02, np.inf],
                labels=[0, 1, 2]
            )

        # 时间序列分割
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
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        early_stopping_rounds: int = 50
    ):
        """
        训练模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            early_stopping_rounds: 早停轮数
        """
        logger.info("Training XGBoost model...")

        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )

            # 验证集评估
            y_pred = self.model.predict(X_val)

            if self.model_type == "classifier":
                accuracy = accuracy_score(y_val, y_pred)
                logger.info(f"Validation Accuracy: {accuracy:.4f}")
            else:
                ic = np.corrcoef(y_pred, y_val)[0, 1]
                logger.info(f"Validation IC: {ic:.4f}")
        else:
            self.model.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """预测"""
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """预测概率"""
        if self.model_type == "classifier":
            return self.model.predict_proba(X)
        else:
            raise ValueError("predict_proba only available for classifier")

    def feature_importance(self, feature_names: list) -> pd.DataFrame:
        """获取特征重要性"""
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

        return importance_df

    def shap_values(self, X: pd.DataFrame):
        """
        计算 SHAP 值（需要安装 shap 库）

        Args:
            X: 特征数据

        Returns:
            SHAP values
        """
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
            return explainer, shap_values
        except ImportError:
            logger.warning("shap not installed. Run: pip install shap")
            return None, None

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
    model = XGBoostModel(
        model_type="classifier",
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05
    )

    # TODO: 加载数据并训练
    print("XGBoost model initialized")