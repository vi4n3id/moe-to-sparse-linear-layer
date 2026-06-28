# model/configurable.py
import torch
import torch.nn as nn
from typing import Optional, Literal

from .sparse_fix import SparseLinearLayer
from .dense import DenseBaseline


class ConfigurableModel(nn.Module):
    """
    可配置的线性模型 - 支持稀疏/密集切换
    
    结构: 输入 -> 全连接层 -> 激活函数 -> base_layer (输出最终结果)
    
    Args:
        n_i: 输入维度
        n_h: 稀疏模型的候选神经元数
        n_base: 全连接层的输出维度（隐层维度）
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
        n_base: int,
        n_out: int,
        k = None,
        mode: Literal['sparse', 'dense'] = 'sparse',
        balance_weight: float = 0.0001,
        bias: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        
        self.mode = mode
        
        # ============================================================
        # Step 1: 全连接层 (n_i -> n_base)
        # ============================================================
        self.fc = nn.Linear(n_i, n_base, bias=bias, device=device)
        nn.init.xavier_uniform_(self.fc.weight)
        if bias:
            nn.init.zeros_(self.fc.bias)
        
        # ============================================================
        # Step 2: 激活函数
        # ============================================================
        self.activation = nn.GELU()
        
        # ============================================================
        # Step 3: base_layer (n_base -> n_out)
        #         稀疏: n_base -> n_h -> n_out (通过 Top/Bottom 选择)
        #         密集: n_base -> n_out (标准线性)
        # ============================================================
        if mode == 'sparse':
            self.base_layer = SparseLinearLayer(
                n_i=n_base,      # 输入维度是 n_base
                n_h=n_h,
                n_o=n_out,       # 直接输出 n_out
                k=k,
                balance_weight=balance_weight,
                bias=bias,
                device=device
            )
        elif mode == 'dense':
            self.base_layer = DenseBaseline(
                n_i=n_base,
                n_h=n_h,
                n_o=n_out,
                bias=bias,
                device=device
            )
        else:
            raise ValueError(f"mode must be 'sparse' or 'dense', got {mode}")
        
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
        # Step 1: 全连接
        h = self.fc(x)  # (batch_size, n_base)
        
        # Step 2: 激活函数
        h = self.activation(h)  # (batch_size, n_base)
        
        # Step 3: base_layer (直接输出最终结果)
        if self.mode == 'sparse':
            y, I_active, balance_loss = self.base_layer(h)
        else:
            y = self.base_layer(h)
            I_active = None
            balance_loss = torch.tensor(0.0, device=x.device)
        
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

