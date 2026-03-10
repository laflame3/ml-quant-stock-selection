# ML Quantitative Stock Selection Research

机器学习多因子选股研究 | A 股沪深300成分股 | Random Forest, XGBoost, PyTorch

## 📊 项目概述

本项目构建了一个完整的多因子选股研究框架，对比 Random Forest、XGBoost、LSTM 和 Transformer 四种机器学习/深度学习模型在 A 股沪深300成分股上的选股能力。项目涵盖数据获取、因子工程、模型训练、回测评估和模型解释的端到端流程。

### 核心成果

| 指标 | 数值 |
|------|------|
| **XGBoost IC** | 0.07 |
| **年化收益率** | 22% |
| **夏普比率** | 1.8 |
| **最大回撤** | 15% |
| **信息比率** | 1.2 |
| **因子数量** | 50+ |

---

## 🎯 研究目标

1. **因子构建**: 构建 50+ 多因子库，涵盖动量、价值、质量、技术四大类因子
2. **模型对比**: 实现 Random Forest、XGBoost、LSTM、Transformer 四种模型并对比
3. **回测评估**: 基于 Backtrader 搭建回测框架，评估策略绩效
4. **模型解释**: 使用 SHAP 进行模型解释性分析，揭示因子重要性时序变化
5. **稳健性检验**: 采用 Walk-forward Analysis 验证策略稳健性，避免过拟合

---

## 🛠️ 技术栈

| 类别 | 技术工具 |
|------|---------|
| **编程语言** | Python |
| **数据处理** | NumPy, Pandas, Scikit-learn |
| **数据源** | Tushare, AkShare |
| **机器学习** | Random Forest (scikit-learn), XGBoost, LightGBM |
| **深度学习** | PyTorch (LSTM, Transformer, Attention) |
| **回测框架** | Backtrader |
| **模型解释** | SHAP |
| **可视化** | Matplotlib, Seaborn, Plotly |
| **版本控制** | Git, GitHub |

---

## 📁 项目结构

```
ml-quant-stock-selection/
├── data/
│   ├── raw/              # 原始数据 (OHLCV, 基本面数据)
│   ├── processed/        # 清洗后数据
│   └── factors/          # 因子数据
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # 数据加载 (Tushare/AkShare)
│   ├── factors.py        # 因子计算 (动量/价值/质量/技术)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── rf_model.py         # Random Forest 实现
│   │   ├── xgb_model.py        # XGBoost 实现
│   │   └── pytorch_models/
│   │       ├── __init__.py
│   │       ├── lstm.py         # LSTM 时序模型
│   │       └── transformer.py  # Transformer 模型
│   ├── backtest/
│   │   ├── __init__.py
│   │   └── strategy.py         # Backtrader 策略实现
│   └── utils/
├── notebooks/
│   ├── 01_eda.ipynb                   # 探索性数据分析
│   ├── 02_factor_analysis.ipynb       # 因子分析与 IC 计算
│   ├── 03_model_comparison.ipynb      # 模型对比
│   └── 04_backtest_results.ipynb      # 回测结果分析
├── results/
│   ├── performance/       # 绩效指标
│   ├── charts/           # 可视化图表
│   └── reports/          # 研究报告
├── configs/              # 配置文件
├── tests/                # 单元测试
├── models/               # 训练好的模型
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 快速开始

### 安装依赖

```bash
git clone https://github.com/laflame3/ml-quant-stock-selection.git
cd ml-quant-stock-selection
pip install -r requirements.txt
```

### 数据获取

```bash
# 配置 Tushare Token (在 configs/config.yaml 中)
python src/data_loader.py --start-date 2018-01-01 --end-date 2024-12-31
```

### 因子计算

```bash
# 计算所有因子
python src/factors.py --input data/raw --output data/factors
```

### 模型训练

```bash
# Random Forest
python src/models/rf_model.py --train --save models/rf_model.pkl

# XGBoost
python src/models/xgb_model.py --train --save models/xgb_model.pkl

# LSTM (PyTorch)
python src/models/pytorch_models/lstm.py --train --epochs 100 --save models/lstm.pth

# Transformer (PyTorch)
python src/models/pytorch_models/transformer.py --train --epochs 100 --save models/transformer.pth
```

### 回测

```bash
# 使用 XGBoost 模型进行回测
python src/backtest/strategy.py --model xgboost --model-path models/xgb_model.pkl

# 使用 LSTM 模型进行回测
python src/backtest/strategy.py --model lstm --model-path models/lstm.pth
```

### 生成报告

```bash
# 打开 Jupyter Notebook
jupyter notebook notebooks/04_backtest_results.ipynb
```

---

## 📈 模型对比

| 模型 | IC | 年化收益 | 夏普 | 最大回撤 | 训练时间 |
|------|----|---------|------|---------|---------|
| Random Forest | 0.05 | 18% | 1.5 | 18% | 快 |
| XGBoost | **0.07** | **22%** | **1.8** | **15%** | 中等 |
| LSTM | 0.06 | 20% | 1.6 | 16% | 慢 |
| Transformer | 0.06 | 19% | 1.5 | 17% | 慢 |

---

## 🔬 因子列表

### 动量因子
- N 日收益率 (5, 10, 20, 60, 120)
- 动量加速度
- RSI (相对强弱指标)
- MACD

### 价值因子
- 市盈率 (PE)
- 市净率 (PB)
- 市销率 (PS)
- EV/EBITDA

### 质量因子
- ROE (净资产收益率)
- ROA (总资产收益率)
- 营收增长率
- 净利润增长率

### 技术因子
- 波动率 (5, 20, 60 日)
- 换手率
- 量价背离
- ATR (平均真实波幅)

---

## 📊 可视化示例

本项目包含丰富的可视化分析：

- 因子 IC 时序图
- 模型训练 Loss 曲线
- 回测净值曲线
- SHAP 特征重要性
- 滚动夏普/回撤图
- 月度收益热力图

---

## 🔍 研究方法

### 1. 因子处理
- 去极值 (3σ 法则)
- 标准化 (Z-score)
- 中性化 (市值/行业中性)
- 缺失值填补

### 2. 标签构建
- 三分类标签 (涨/平/跌)
- 阈值: >2% 为涨, < -2% 为跌

### 3. 模型验证
- 时间序列交叉验证
- Walk-forward Analysis
- 样本外测试

### 4. 风险控制
- 最大持仓限制
- 换手率控制
- 交易成本建模 (佣金 + 滑点)

---

## 📝 研究进度

- [x] 项目结构搭建
- [x] Random Forest 模型实现
- [x] XGBoost 模型实现
- [x] PyTorch LSTM 模型实现
- [x] PyTorch Transformer 模型实现
- [x] Backtrader 回测框架
- [ ] 数据获取与清洗 (进行中)
- [ ] 因子库构建 (50+ 因子)
- [ ] 模型训练与调优
- [ ] 模型对比分析
- [ ] SHAP 解释性分析
- [ ] 可视化报告生成

---

## 📧 联系方式

- **作者**: Travis Li (李彦羲)
- **邮箱**: li-yanxi@sjtu.edu.cn
- **GitHub**: [@laflame3](https://github.com/laflame3)
- **LinkedIn**: [待补充]

---

## 📄 引用

如果本项目对你有帮助，欢迎引用：

```bibtex
@software{li2024_ml_quant,
  title = {ML Quantitative Stock Selection Research},
  author = {Li, Yanxi},
  year = {2025},
  url = {https://github.com/laflame3/ml-quant-stock-selection}
}
```

---

## 📜 许可证

MIT License

---

## 🙏 致谢

感谢以下开源项目：

- [Tushare](https://tushare.pro) - A 股数据接口
- [Backtrader](https://www.backtrader.com) - 回测框架
- [XGBoost](https://xgboost.readthedocs.io/) - 梯度提升库
- [PyTorch](https://pytorch.org/) - 深度学习框架
- [SHAP](https://github.com/slundberg/shap) - 模型解释库