import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SparseSelectAndCompute(torch.autograd.Function):
    """
    稀疏选择与计算的自定义算子 - 固定投票版本（支持 3D 输入）
    """
    @staticmethod
    def forward(ctx, u, W, V, x, bias_W, bias_V, k):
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
        
        return grad_u, grad_W, grad_V, grad_x, grad_bias_W, grad_bias_V, None, None


class SparseLinearLayer(nn.Module):
    """
    稀疏线性层 - 固定连接版本（均匀打乱）
    支持 2D (batch, n_i) 和 3D (batch, seq_len, n_i) 输入
    
    Args:
        n_i: 输入维度
        n_h: 候选神经元数
        n_o: 输出维度
        k: 实际激活的神经元数
        balance_weight: 负载均衡损失权重
        bias: 是否使用偏置
        device: 设备
    """
    def __init__(
        self,
        n_i: int,
        n_h: int,
        n_o: int,
        k: int,
        balance_weight: float = 0.001,
        bias: bool = True,
        device: Optional[torch.device] = None,
        detach_u = False
    ):
        super().__init__()
        
        assert k <= n_h, f"k ({k}) must be <= n_h ({n_h})"
        assert k > 0, "k must be positive"
        
        self.n_i = n_i
        self.n_h = n_h
        self.n_o = n_o
        self.k = k
        self.balance_weight = balance_weight
        
        # ============================================================
        # 权重参数
        # ============================================================
        self.W = nn.Parameter(torch.randn(n_h, n_i, device=device) * 0.1)
        self.V = nn.Parameter(torch.randn(n_o, n_h, device=device) * 0.1)
        
        # 投票权重：每个输入 i 固定连接 k 个神经元
        self.vote_weights = nn.Parameter(torch.randn(n_i, k, device=device) * 0.01)
        
        # 偏置参数
        self.bias_W = nn.Parameter(torch.zeros(n_h, device=device)) if bias else None
        self.bias_V = nn.Parameter(torch.zeros(n_o, device=device)) if bias else None
        
        # ============================================================
        # 构建固定的投票连接（均匀打乱）
        # ============================================================
        fixed_indices = self._build_uniform_indices(n_i, n_h, k)
        self.register_buffer('fixed_indices', fixed_indices.to(device))
        self.detach_u = detach_u
    
    def _build_uniform_indices(self, n_i: int, n_h: int, k: int) -> torch.Tensor:
        """
        构建均匀覆盖的固定索引
        保证每个神经元被投票的次数尽量均匀
        """
        total_votes = n_i * k
        votes_per_neuron = total_votes // n_h
        remainder = total_votes % n_h
        
        # 创建票池
        pool = []
        for j in range(n_h):
            pool.extend([j] * votes_per_neuron)
        for j in range(remainder):
            pool.append(j)
        
        # 打乱票池
        shuffled_pool = torch.randperm(len(pool))
        pool = torch.tensor(pool)[shuffled_pool]
        
        fixed_indices = pool.reshape(n_i, k)
        
        # 统计信息
        vote_count = torch.zeros(n_h)
        for i in range(n_i):
            for j in range(k):
                vote_count[fixed_indices[i, j]] += 1
        
        print(f"  Vote distribution: min={vote_count.min()}, max={vote_count.max()}, mean={vote_count.mean()}")
        print(f"  Neurons with votes: {(vote_count > 0).sum().item()}/{n_h}")
        
        return fixed_indices
    
    def _compute_u_sparse(self, x: torch.Tensor) -> torch.Tensor:
        """
        固定连接版本：使用预先分配的固定索引
        支持 2D 和 3D 输入
        """
        batch_size = x.shape[0]
        device = x.device
        n_i = self.n_i
        k = self.k
        
        # 检查输入维度
        if x.dim() == 3:
            # (batch, seq_len, n_i) -> (batch * seq_len, n_i)
            batch, seq_len, n_i = x.shape
            x_flat = x.reshape(batch * seq_len, n_i)
            is_3d = True
        else:
            x_flat = x
            seq_len = 1
            is_3d = False
        
        # 固定索引 (n_i, k)
        cand_idx = self.fixed_indices  # (n_i, k)
        
        # 投票权重 (n_i, k) - 所有位置都可学习
        cand_vals = self.vote_weights  # (n_i, k)
        
        # 计算贡献: (batch, n_i, k)
        contrib = x_flat.unsqueeze(-1) * cand_vals.unsqueeze(0)  # (batch, n_i, k)
        
        # 展平累加
        u_flat = torch.zeros(x_flat.shape[0], self.n_h, device=device)
        flat_idx = cand_idx.reshape(-1)  # (n_i * k,)
        flat_contrib = contrib.reshape(x_flat.shape[0], -1)  # (batch, n_i * k)
        u_flat.index_add_(dim=1, index=flat_idx, source=flat_contrib)
        
        # 如果是 3D，恢复形状
        if is_3d:
            u = u_flat.reshape(batch, seq_len, self.n_h)
        else:
            u = u_flat
        
        return u
    
    def _compute_balance_loss(self, indices: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        计算负载均衡损失
        支持 2D 和 3D 输入
        """
        batch_size = indices.shape[0]
        device = indices.device
        
        # 如果是 3D，展平
        if indices.dim() == 3:
            # (batch, seq_len, k) -> (batch * seq_len, k)
            seq_len = indices.shape[1]
            indices_flat = indices.reshape(-1, self.k)
            u_flat = u.reshape(-1, self.n_h)
        else:
            indices_flat = indices
            u_flat = u
        
        # 使用 softmax 得到概率分布
        p = F.softmax(u_flat, dim=-1)  # (batch, n_h)
        p_selected = torch.gather(p, dim=1, index=indices_flat)  # (batch, k)
        
        # 使用概率作为权重
        freq = torch.zeros(self.n_h, device=device)
        freq.scatter_add_(
            dim=0,
            index=indices_flat.reshape(-1),
            src=p_selected.reshape(-1)
        )
        f = freq / batch_size
        
        target_freq = 1.0 / self.n_h
        balance_loss = self.balance_weight * self.n_h * ((f - target_freq) ** 2).sum()
        
        return balance_loss
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        支持 2D (batch, n_i) 和 3D (batch, seq_len, n_i) 输入
        
        Returns:
            y: 输出 (batch, n_o) 或 (batch, seq_len, n_o)
            I_active: 激活的神经元索引 (batch, k) 或 (batch, seq_len, k)
            balance_loss: 负载均衡损失 (scalar)
        """
        # 检查输入维度
        if x.dim() == 3:
            batch, seq_len, n_i = x.shape
            x_flat = x.reshape(batch * seq_len, n_i)
            is_3d = True
        else:
            x_flat = x
            seq_len = 1
            is_3d = False
        
        u = self._compute_u_sparse(x_flat)
        if self.detach_u:
            u = u.detach()
        
        y_flat, I_active_flat = SparseSelectAndCompute.apply(
            u, self.W, self.V, x_flat,
            self.bias_W, self.bias_V,
            self.k
        )
        
        # 计算平衡损失（在展平数据上）
        balance_loss = self._compute_balance_loss(I_active_flat, u)
        
        # 如果是 3D，恢复形状
        if is_3d:
            y = y_flat.reshape(batch, seq_len, self.n_o)
            I_active = I_active_flat.reshape(batch, seq_len, self.k)
        else:
            y = y_flat
            I_active = I_active_flat
        
        return y, I_active, balance_loss
    
    def extra_repr(self) -> str:
        return f"n_i={self.n_i}, n_h={self.n_h}, n_o={self.n_o}, k={self.k}"