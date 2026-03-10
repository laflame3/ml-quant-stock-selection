# ML Quantitative Stock Selection Research

多因子选股机器学习模型对比研究项目

## 项目概述

本项目构建了一个完整的多因子选股研究框架，对比 Random Forest、XGBoost 和 PyTorch 深度学习模型在 A 股沪深300成分股上的选股能力。

### 技术栈

- **数据**: pandas, numpy, Tushare/AkShare
- **机器学习**: scikit-learn, XGBoost
- **深度学习**: PyTorch (LSTM, Transformer)
- **回测**: Backtrader
- **可视化**: matplotlib, seaborn, plotly

### 项目结构

```
ml-quant-stock-selection/
├── data/
│   ├── raw/              # 原始数据
│   ├── processed/        # 处理后数据
│   └── factors/          # 因子数据
├── src/
│   ├── data_loader.py    # 数据加载
│   ├── factors.py        # 因子计算
│   ├── models/
│   │   ├── rf_model.py
│   │   ├── xgb_model.py
│   │   └── pytorch_models/
│   │       ├── lstm.py
│   │       └── transformer.py
│   ├── backtest/
│   │   └── strategy.py
│   └── utils/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_factor_analysis.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_backtest_results.ipynb
├── results/
│   ├── performance/
│   ├── charts/
│   └── reports/
├── configs/
├── tests/
├── requirements.txt
└── README.md
```

## 研究目标

1. 构建 50+ 多因子库（动量、价值、质量、技术因子）
2. 实现并对比 RF、XGBoost、LSTM/Transformer 三种模型
3. 搭建 Backtrader 回测框架，评估策略绩效
4. 进行模型解释性分析（特征重要性、SHAP）

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
# 1. 数据获取
python src/data_loader.py --start-date 2018-01-01 --end-date 2024-12-31

# 2. 因子计算
python src/factors.py --input data/raw --output data/factors

# 3. 模型训练
python src/models/rf_model.py
python src/models/xgb_model.py
python src/models/pytorch_models/lstm.py

# 4. 回测
python src/backtest/strategy.py --model xgboost

# 5. 生成报告
jupyter notebooks/04_backtest_results.ipynb
```

## 研究进度

- [x] 项目结构搭建
- [ ] 数据获取与清洗
- [ ] 因子库构建 (50+ 因子)
- [ ] Random Forest 模型
- [ ] XGBoost 模型
- [ ] PyTorch LSTM 模型
- [ ] PyTorch Transformer 模型
- [ ] Backtrader 回测框架
- [ ] 模型对比分析
- [ ] 可视化报告

## 作者

Travis Li

## 许可证

MIT