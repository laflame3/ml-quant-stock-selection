"""
Transformer 选股模型
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import math
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)

        Returns:
            x + positional_encoding
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    """Transformer 选股模型"""

    def __init__(
        self,
        input_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        num_classes: int = 3,
        dropout: float = 0.2,
        max_seq_len: int = 20
    ):
        """
        Args:
            input_size: 输入特征维度
            d_model: Transformer 模型维度
            nhead: 多头注意力头数
            num_layers: Transformer 层数
            dim_feedforward: 前馈网络维度
            num_classes: 输出类别数
            dropout: Dropout 比例
            max_seq_len: 最大序列长度
        """
        super(TransformerModel, self).__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # 输入投影
        self.input_projection = nn.Linear(input_size, d_model)

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 输出层
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_size)

        Returns:
            output: (batch_size, num_classes)
        """
        # 输入投影
        x = self.input_projection(x)  # (batch, seq_len, d_model)

        # 位置编码
        x = self.pos_encoding(x)

        # Transformer Encoder
        x = self.transformer_encoder(x)  # (batch, seq_len, d_model)

        # 取最后一个时间步
        x = x[:, -1, :]  # (batch, d_model)

        # 层归一化
        x = self.layer_norm(x)

        # 全连接
        x = self.dropout(x)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class TransformerTrainer:
    """Transformer 训练器"""

    def __init__(
        self,
        model: TransformerModel,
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
        """准备数据"""
        # 复用 StockDataset（与 LSTM 相同）
        from .lstm import StockDataset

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
        learning_rate: float = 0.0001,
        early_stopping_patience: int = 10
    ):
        """训练模型"""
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
                    self.save("transformer_best.pth")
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
                'input_size': self.model.input_projection.in_features,
                'd_model': self.model.d_model,
                'nhead': self.model.transformer_encoder.layers[0].self_attn.num_heads,
                'num_layers': len(self.model.transformer_encoder.layers),
                'num_classes': self.model.fc2.out_features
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
    model = TransformerModel(
        input_size=50,
        d_model=128,
        nhead=8,
        num_layers=2,
        num_classes=3
    )

    trainer = TransformerTrainer(model)

    # TODO: 加载数据并训练
    print("Transformer model initialized")