import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import time


class SparseSelectAndCompute(torch.autograd.Function):
    """
    稀疏选择与计算的自定义算子 - 完全向量化版本
    """
    @staticmethod
    def forward(ctx, u, W, V, x, bias_W, bias_V, k, half_k, sorted_indices):
        batch_size = x.shape[0]
        n_i = x.shape[1]
        n_h = W.shape[0]
        n_o = V.shape[0]
        device = x.device
        
        # Step 1: 选择 Top-k 神经元
        p = F.softmax(u, dim=-1)
        values, I_active = torch.topk(p, k, dim=-1)
        
        # Step 2: 收集选中的 W 行
        W_expanded = W.unsqueeze(0).expand(batch_size, -1, -1)
        idx_W = I_active.unsqueeze(-1).expand(-1, -1, n_i)
        W_selected = torch.gather(W_expanded, dim=1, index=idx_W)
        
        # Step 3: 计算 s = W_selected @ x
        s = torch.bmm(W_selected, x.unsqueeze(-1)).squeeze(-1)
        
        # W 的偏置
        if bias_W is not None:
            bias_W_expanded = bias_W.unsqueeze(0).expand(batch_size, -1)
            b_W_selected = torch.gather(bias_W_expanded, dim=1, index=I_active)
            s = s + b_W_selected
        
        # Step 4: 非线性激活
        h = F.gelu(s)
        
        # Step 5: 收集选中的 V 列
        V_expanded = V.unsqueeze(0).expand(batch_size, -1, -1)
        idx_V = I_active.unsqueeze(1).expand(-1, n_o, -1)
        V_selected = torch.gather(V_expanded, dim=2, index=idx_V)
        
        # Step 6: 计算 y = V_selected @ h
        y = torch.bmm(V_selected, h.unsqueeze(-1)).squeeze(-1)
        
        # V 的偏置（输出偏置）
        if bias_V is not None:
            y = y + bias_V
        
        ctx.save_for_backward(
            u, W, V, x,
            s, h, I_active,
            W_selected, V_selected,
            bias_W, bias_V
        )
        ctx.k = k
        ctx.n_i = n_i
        ctx.n_h = n_h
        ctx.n_o = n_o
        ctx.has_bias_W = bias_W is not None
        ctx.has_bias_V = bias_V is not None
        
        return y, I_active
    
    @staticmethod
    def backward(ctx, grad_y, grad_I_active):
        u, W, V, x, s, h, I_active, W_selected, V_selected, bias_W, bias_V = ctx.saved_tensors
        batch_size = x.shape[0]
        k = ctx.k
        n_i = ctx.n_i
        n_h = ctx.n_h
        n_o = ctx.n_o
        device = x.device
        
        # 计算 h 的梯度
        grad_h = torch.bmm(V_selected.transpose(1, 2), grad_y.unsqueeze(-1)).squeeze(-1)
        
        # GELU 导数
        sqrt_2 = torch.sqrt(torch.tensor(2.0, device=device))
        sqrt_2pi = torch.sqrt(torch.tensor(2 * 3.141592653589793, device=device))
        grad_s = grad_h * (0.5 * (1 + torch.erf(s / sqrt_2)) + 
                          s * torch.exp(-s**2 / 2) / sqrt_2pi)
        
        # STE: 将 grad_s 传递到 u
        grad_u = torch.zeros(batch_size, n_h, device=device)
        grad_u.scatter_(dim=1, index=I_active, src=grad_s)
        
        # 计算 W 的梯度
        grad_W_selected = torch.bmm(grad_s.unsqueeze(-1), x.unsqueeze(1))
        grad_W = torch.zeros(n_h, n_i, device=device)
        grad_W.index_add_(
            dim=0,
            index=I_active.reshape(-1),
            source=grad_W_selected.reshape(-1, n_i)
        )
        
        # 计算 V 的梯度
        grad_V_selected = torch.bmm(grad_y.unsqueeze(-1), h.unsqueeze(1))
        grad_V = torch.zeros(n_o, n_h, device=device)
        grad_V_selected_reshaped = grad_V_selected.permute(1, 0, 2).reshape(n_o, -1)
        grad_V.index_add_(
            dim=1,
            index=I_active.reshape(-1),
            source=grad_V_selected_reshaped
        )
        
        # 计算 x 的梯度
        grad_x = torch.bmm(W_selected.transpose(1, 2), grad_s.unsqueeze(-1)).squeeze(-1)
        
        # 计算 bias_W 的梯度 (隐层偏置)
        if ctx.has_bias_W:
            grad_bias_W = torch.zeros(n_h, device=device)
            grad_bias_W.index_add_(
                dim=0,
                index=I_active.reshape(-1),
                source=grad_s.reshape(-1)
            )
        else:
            grad_bias_W = None
        
        # 计算 bias_V 的梯度 (输出偏置)
        if ctx.has_bias_V:
            grad_bias_V = grad_y.sum(dim=0)  # (n_o,)
        else:
            grad_bias_V = None
        
        return grad_u, grad_W, grad_V, grad_x, grad_bias_W, grad_bias_V, None, None, None


class SparseLinearLayer(nn.Module):
    """
    稀疏线性层 - 完全向量化版本
    """
    def __init__(
        self,
        n_i: int,
        n_h: int,
        n_o: int,
        k: int,
        balance_weight: float = 0.001,
        bias: bool = True,
        device: Optional[torch.device] = None
    ):
        super().__init__()
        
        assert k <= n_h, f"k ({k}) must be <= n_h ({n_h})"
        assert k > 0, "k must be positive"
        assert k % 2 == 0, f"k ({k}) must be even for Top/Bottom split"
        
        self.n_i = n_i
        self.n_h = n_h
        self.n_o = n_o
        self.k = k
        self.half_k = k // 2
        self.balance_weight = balance_weight
        
        # 权重参数
        self.W = nn.Parameter(torch.randn(n_h, n_i, device=device) * 0.1)
        self.V = nn.Parameter(torch.randn(n_o, n_h, device=device) * 0.1)
        self.W_s = nn.Parameter(torch.randn(n_i, n_h, device=device) * 0.1)
        
        # 偏置参数
        self.bias_W = nn.Parameter(torch.zeros(n_h, device=device)) if bias else None  # 隐层偏置
        self.bias_V = nn.Parameter(torch.zeros(n_o, device=device)) if bias else None  # 输出偏置
        
        # 有序列表
        self.register_buffer('sorted_values', torch.zeros(n_i, n_h, device=device))
        self.register_buffer('sorted_indices', torch.zeros(n_i, n_h, dtype=torch.long, device=device))
        self._rebuild_sorted_lists()
    
    def _rebuild_sorted_lists(self):
        sorted_vals, sorted_idx = torch.sort(self.W_s, dim=-1, descending=True)
        self.sorted_values.data = sorted_vals
        self.sorted_indices.data = sorted_idx
    

    def _compute_u_sparse(self, x: torch.Tensor) -> torch.Tensor:
        """
        全向量化版本：用矩阵运算替代所有循环
        """
        batch_size = x.shape[0]
        device = x.device
        n_i = self.n_i
        k = self.k
        
        # 一次性获取所有候选索引 (n_i, k)
        cand_idx = torch.cat([
            self.sorted_indices[:, :self.half_k],
            self.sorted_indices[:, -self.half_k:]
        ], dim=1)  # (n_i, k)
        
        # 一次性获取所有权重 (n_i, k)
        cand_vals = torch.gather(self.W_s, dim=1, index=cand_idx)  # (n_i, k)
        
        # 计算贡献: (batch, n_i, k)
        # x: (batch, n_i) -> (batch, n_i, 1)
        # cand_vals: (n_i, k) -> (1, n_i, k)
        contrib = x.unsqueeze(-1) * cand_vals.unsqueeze(0)  # (batch, n_i, k)
        
        # 展平累加
        u = torch.zeros(batch_size, self.n_h, device=device)
        flat_idx = cand_idx.reshape(-1)  # (n_i * k,)
        flat_contrib = contrib.reshape(batch_size, -1)  # (batch, n_i * k)
        u.index_add_(dim=1, index=flat_idx, source=flat_contrib)
        
        return u
    
    # def _compute_u_sparse(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     动态随机采样 - 向量化版本（无循环）
    #     """
    #     batch_size = x.shape[0]
    #     device = x.device
    #     n_i = self.n_i
    #     n_h = self.n_h
    #     k = self.k
        
    #     # ============================================================
    #     # 一次性生成所有随机索引 (n_i, k)
    #     # 用 argsort 替代循环的 randperm
    #     # ============================================================
    #     # 生成 (n_i, n_h) 的随机数，然后取 top-k
    #     rand_vals = torch.rand(n_i, n_h, device=device)
    #     cand_idx = torch.topk(rand_vals, k, dim=-1).indices  # (n_i, k)
        
    #     # ============================================================
    #     # 获取权重并计算贡献
    #     # ============================================================
    #     cand_vals = torch.gather(self.W_s, dim=1, index=cand_idx)  # (n_i, k)
    #     contrib = x.unsqueeze(-1) * cand_vals.unsqueeze(0)  # (batch, n_i, k)
        
    #     u = torch.zeros(batch_size, n_h, device=device)
    #     flat_idx = cand_idx.reshape(-1)
    #     flat_contrib = contrib.reshape(batch_size, -1)
    #     u.index_add_(dim=1, index=flat_idx, source=flat_contrib)
        
    #     return u

    def _compute_balance_loss(self, indices: torch.Tensor) -> torch.Tensor:
        batch_size = indices.shape[0]
        device = indices.device
        
        freq = torch.zeros(self.n_h, device=device)
        freq.scatter_add_(
            dim=0,
            index=indices.reshape(-1),
            src=torch.ones(batch_size * self.k, device=device)
        )
        f = freq / batch_size
        
        target_freq = 1.0 / self.n_h
        balance_loss = self.balance_weight * self.n_h * ((f - target_freq) ** 2).sum()
        
        return balance_loss
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self._compute_u_sparse(x)
        # u = u.detach()
        y, I_active = SparseSelectAndCompute.apply(
            u, self.W, self.V, x, 
            self.bias_W, self.bias_V,
            self.k, self.half_k, self.sorted_indices
        )
        balance_loss = self._compute_balance_loss(I_active)
        
        return y, I_active, balance_loss
    
    def update_sorted_lists(self):
        self._rebuild_sorted_lists()
    
    def extra_repr(self) -> str:
        return f"n_i={self.n_i}, n_h={self.n_h}, n_o={self.n_o}, k={self.k}"
