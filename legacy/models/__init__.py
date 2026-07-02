"""
模型模块
"""

from .rf_model import RandomForestModel
from .xgb_model import XGBoostModel

__all__ = ["RandomForestModel", "XGBoostModel"]