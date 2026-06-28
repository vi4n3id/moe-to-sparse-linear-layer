# model/configurable.py
import torch
import torch.nn as nn
from typing import Optional, Literal

from .sparse_fix import SparseLinearLayer
from .dense import DenseBaseline


class ConfigurableModel(nn.Module):
    """
    可配置的线性模型 - 支持稀疏/密集切换
    
    结构: 输入 -> base_layer (输出中间特征) -> 激活函数 -> 输出映射层 -> 输出
    
    Args:
        n_i: 输入维度
        n_h: 稀疏模型的候选神经元数
        n_base: base_layer 的输出维度（隐层维度）
        n_out: 最终输出维度
        k: 稀疏模型激活的神经元数量
        mode: 'sparse' 或 'dense'
        balance_weight: 稀疏模型的平衡损失权重
        bias: 是否使用偏置
        device: 设备
    """
    
    def __init__(
        self,
        n_i: int,
        n_h: int,
        n_base: int,  # base_layer 的输出维度 = k
        n_out: int,   # 最终输出维度
        k: int,
        mode: Literal['sparse', 'dense'] = 'sparse',
        balance_weight: float = 0.001,
        bias: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        
        self.mode = mode
        
        # ============================================================
        # Step 1: 选择基础层
        # ============================================================
        if mode == 'sparse':
            # SparseLinearLayer 的 n_o = n_base (中间维度)
            self.base_layer = SparseLinearLayer(
                n_i=n_i,
                n_h=n_h,
                n_o=n_base,  # base_layer 输出 n_base 维
                k=k,
                balance_weight=balance_weight,
                bias=bias,
                device=device
            )
        elif mode == 'dense':
            # DenseBaseline 的 n_o = n_base (中间维度)
            self.base_layer = DenseBaseline(
                n_i=n_i,
                n_o=n_base,  # base_layer 输出 n_base 维
                k=k,
                bias=bias,
                device=device
            )
        else:
            raise ValueError(f"mode must be 'sparse' or 'dense', got {mode}")
        
        # ============================================================
        # Step 2: 激活函数
        # ============================================================
        self.activation = nn.GELU()
        
        # ============================================================
        # Step 3: 输出映射层 (n_base -> n_out)
        # ============================================================
        self.output_layer = nn.Linear(n_base, n_out, bias=bias, device=device)
        nn.init.xavier_uniform_(self.output_layer.weight)
        if bias:
            nn.init.zeros_(self.output_layer.bias)
        
        # 记录配置
        self.n_i = n_i
        self.n_h = n_h
        self.n_base = n_base
        self.n_out = n_out
        self.k = k
        self.config = {
            'mode': mode,
            'balance_weight': balance_weight,
            'bias': bias,
        }
    
    def forward(self, x: torch.Tensor):
        """
        前向传播
        
        Returns:
            y: 最终输出 (batch_size, n_out)
            I_active: 稀疏模型的激活索引（密集模式返回 None）
            balance_loss: 稀疏模型的平衡损失（密集模式返回 0）
        """
        if self.mode == 'sparse':
            # SparseLinearLayer 返回 (y_base, I_active, balance_loss)
            # y_base 是 (batch_size, n_base)
            y_base, I_active, balance_loss = self.base_layer(x)
        else:
            # DenseBaseline 返回 (batch_size, n_base)
            y_base = self.base_layer(x)
            I_active = None
            balance_loss = torch.tensor(0.0, device=x.device)
        
        # 激活函数
        h = self.activation(y_base)  # (batch_size, n_base)
        
        # 输出映射
        y = self.output_layer(h)  # (batch_size, n_out)
        
        return y, I_active, balance_loss
    
    def update_sorted_lists(self):
        """更新稀疏模型的有序列表"""
        if self.mode == 'sparse' and hasattr(self.base_layer, 'update_sorted_lists'):
            self.base_layer.update_sorted_lists()
    
    def get_config(self) -> dict:
        """获取模型配置"""
        return self.config
    
    def extra_repr(self) -> str:
        return f"mode={self.mode}, n_base={self.n_base}, n_out={self.n_out}, n_h={self.n_h}"


# ============================================================
# 便捷创建函数
# ============================================================
def create_sparse_model(
    n_i: int,
    n_h: int,
    n_base: int,
    n_out: int,
    k: int,
    balance_weight: float = 0.0001,
    bias: bool = True,
    device: Optional[torch.device] = None,
) -> ConfigurableModel:
    """创建稀疏模型"""
    return ConfigurableModel(
        n_i=n_i,
        n_h=n_h,
        n_base=n_base,
        n_out=n_out,
        k=k,
        mode='sparse',
        balance_weight=balance_weight,
        bias=bias,
        device=device,
    )


def create_dense_model(
    n_i: int,
    n_base: int,
    n_out: int,
    bias: bool = True,
    device: Optional[torch.device] = None,
) -> ConfigurableModel:
    """创建密集模型"""
    return ConfigurableModel(
        n_i=n_i,
        n_h=n_base,  # 密集模型用 n_base 作为隐层维度
        n_base=n_base,
        n_out=n_out,
        k=n_base,  # 密集模型用 n_base 作为实际神经元数
        mode='dense',
        balance_weight=0.0,
        bias=bias,
        device=device,
    )