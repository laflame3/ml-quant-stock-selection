"""
LSTM 选股模型
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class StockDataset(Dataset):
    """股票数据集"""

    def __init__(self, data, labels, seq_len=20):
        """
        Args:
            data: 特征数据 (n_samples, n_features)
            labels: 标签 (n_samples,)
            seq_len: 序列长度
        """
        self.data = data
        self.labels = labels
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        # 获取序列数据
        sequence = self.data[idx:idx + self.seq_len]
        label = self.labels[idx + self.seq_len - 1]
        return torch.FloatTensor(sequence), torch.LongTensor([label])


class LSTMModel(nn.Module):
    """LSTM 选股模型"""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.2,
        bidirectional: bool = False
    ):
        """
        Args:
            input_size: 输入特征维度
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            num_classes: 输出类别数
            dropout: Dropout 比例
            bidirectional: 是否双向 LSTM
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            batch_first=True
        )

        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        # 全连接层
        self.fc1 = nn.Linear(lstm_output_size, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)

        # 归一化
        self.layer_norm = nn.LayerNorm(lstm_output_size)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_size)

        Returns:
            output: (batch_size, num_classes)
        """
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (batch, seq_len, hidden_size)

        # 取最后一个时间步的输出
        if self.bidirectional:
            # 双向：拼接前向和后向的最后输出
            last_output = torch.cat([
                lstm_out[:, -1, :self.hidden_size],
                lstm_out[:, 0, self.hidden_size:]
            ], dim=1)
        else:
            last_output = lstm_out[:, -1, :]

        # 层归一化
        last_output = self.layer_norm(last_output)

        # 全连接
        out = self.dropout(last_output)
        out = self.fc1(out)
        out = torch.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out


class LSTMTrainer:
    """LSTM 训练器"""

    def __init__(
        self,
        model: LSTMModel,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        save_dir: str = "models"
    ):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def prepare_data(
        self,
        factors: pd.DataFrame,
        returns: pd.Series,
        seq_len: int = 20,
        test_size: float = 0.2,
        batch_size: int = 32
    ):
        """
        准备数据

        Args:
            factors: 因子数据
            returns: 收益率
            seq_len: 序列长度
            test_size: 测试集比例
            batch_size: batch size

        Returns:
            train_loader, test_loader
        """
        # 对齐数据
        aligned_data = pd.concat([factors, returns.rename("target")], axis=1).dropna()

        # 转换为三分类标签
        labels = pd.cut(
            aligned_data["target"],
            bins=[-np.inf, -0.02, 0.02, np.inf],
            labels=[0, 1, 2]
        ).astype(int)

        data = aligned_data.drop(columns=["target"]).values

        # 标准化
        data = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-8)

        # 时间序列分割
        split_idx = int(len(data) * (1 - test_size))

        train_data = data[:split_idx]
        train_labels = labels[:split_idx].values
        test_data = data[split_idx:]
        test_labels = labels[split_idx:].values

        # 创建 Dataset
        train_dataset = StockDataset(train_data, train_labels, seq_len)
        test_dataset = StockDataset(test_data, test_labels, seq_len)

        # 创建 DataLoader
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        logger.info(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
        return train_loader, test_loader

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        epochs: int = 100,
        learning_rate: float = 0.001,
        early_stopping_patience: int = 10
    ):
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            learning_rate: 学习率
            early_stopping_patience: 早停耐心值
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y.squeeze())
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y.squeeze()).sum().item()

            train_accuracy = 100 * train_correct / train_total
            avg_train_loss = train_loss / len(train_loader)

            # 验证
            if val_loader:
                val_loss, val_accuracy = self.evaluate(val_loader, criterion)
                scheduler.step(val_loss)

                logger.info(
                    f"Epoch [{epoch+1}/{epochs}] - "
                    f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}% | "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%"
                )

                # 早停
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    self.save("lstm_best.pth")
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                logger.info(
                    f"Epoch [{epoch+1}/{epochs}] - "
                    f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%"
                )

    def evaluate(self, data_loader: DataLoader, criterion=None):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_X, batch_y in data_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                outputs = self.model(batch_X)

                if criterion:
                    loss = criterion(outputs, batch_y.squeeze())
                    total_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y.squeeze()).sum().item()

        avg_loss = total_loss / len(data_loader) if criterion else 0
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def predict(self, data_loader: DataLoader):
        """预测"""
        self.model.eval()
        all_predictions = []

        with torch.no_grad():
            for batch_X, _ in data_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())

        return np.array(all_predictions)

    def save(self, filename: str):
        """保存模型"""
        filepath = self.save_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.model.lstm.input_size,
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers,
                'num_classes': self.model.num_classes,
                'bidirectional': self.model.bidirectional
            }
        }, filepath)
        logger.info(f"Saved model to {filepath}")

    def load(self, filename: str):
        """加载模型"""
        filepath = self.save_dir / filename
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded model from {filepath}")


if __name__ == "__main__":
    # 使用示例
    model = LSTMModel(
        input_size=50,  # 因子数量
        hidden_size=128,
        num_layers=2,
        num_classes=3
    )

    trainer = LSTMTrainer(model)

    # TODO: 加载数据并训练
    print("LSTM model initialized")