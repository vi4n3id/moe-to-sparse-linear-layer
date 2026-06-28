import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import time


class DenseBaseline(nn.Module):
    """
    密集基线模型 - 大小与稀疏层匹配
    W: n_h x n_i  (对应稀疏层选中的 W)
    V: n_o x n_h  (对应稀疏层选中的 V)
    """
    def __init__(
        self,
        n_i: int,
        n_h: int,
        n_o: int,
        bias: bool = True,
        device: Optional[torch.device] = None
    ):
        super().__init__()
        
        self.n_i = n_i
        self.n_o = n_o
        self.n_h = n_h
        
        # W: n_h x n_i (对应稀疏层的 W)
        self.W = nn.Parameter(torch.randn(n_h, n_i, device=device) * 0.1)
        # V: n_o x n_h (对应稀疏层的 V)
        self.V = nn.Parameter(torch.randn(n_o, n_h, device=device) * 0.1)
        # 偏置
        self.bias_W = nn.Parameter(torch.zeros(n_h, device=device)) if bias else None  # 隐层偏置
        self.bias_V = nn.Parameter(torch.zeros(n_o, device=device)) if bias else None  # 输出偏置
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: 输入投影 W @ x
        s = torch.matmul(x, self.W.T)  # (batch_size, n_h)
        
        # 添加隐层偏置
        if self.bias_W is not None:
            s = s + self.bias_W
        
        # Step 2: 激活函数
        h = F.gelu(s)  # (batch_size, n_h)
        
        # Step 3: 输出投影 V @ h
        y = torch.matmul(h, self.V.T)  # (batch_size, n_o)
        
        # 添加输出偏置
        if self.bias_V is not None:
            y = y + self.bias_V
        
        return y
    
    def extra_repr(self) -> str:
        return f"n_i={self.n_i}, n_o={self.n_o}, n_h={self.n_h}"

