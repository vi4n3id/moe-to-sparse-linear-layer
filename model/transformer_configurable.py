# model/transformer_configurable.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal, Tuple

from .sparse_fix import SparseLinearLayer
from .dense import DenseBaseline


class SparseTransformerBlock(nn.Module):
    """
    使用稀疏层作为 FFN 的 Transformer Block
    
    结构:
        x → LayerNorm → MultiHeadAttention → Add
        → LayerNorm → Sparse/Dense FFN → Add
    """
    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_h: int,
        k: int,
        mode: Literal['sparse', 'dense'] = 'sparse',
        balance_weight: float = 0.001,
        bias: bool = True,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
        detach_u = False,
    ):
        super().__init__()
        
        self.mode = mode
        self.d_model = d_model
        
        # ============================================================
        # Multi-Head Self-Attention
        # ============================================================
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_head,
            dropout=dropout,
            batch_first=True,
            device=device
        )
        
        # ============================================================
        # Layer Normalization
        # ============================================================
        self.norm1 = nn.LayerNorm(d_model, device=device)
        self.norm2 = nn.LayerNorm(d_model, device=device)
        
        # ============================================================
        # FFN: Sparse 或 Dense (只有内部有激活函数)
        # ============================================================
        if mode == 'sparse':
            self.ffn = SparseLinearLayer(
                n_i=d_model,
                n_h=n_h,
                n_o=d_model,
                k=k,
                balance_weight=balance_weight,
                bias=bias,
                device=device,
                detach_u=detach_u
            )
        elif mode == 'dense':
            self.ffn = DenseBaseline(
                n_i=d_model,
                n_o=d_model,
                n_h=n_h,
                bias=bias,
                device=device
            )
        else:
            raise ValueError(f"mode must be 'sparse' or 'dense', got {mode}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            y: (batch, seq_len, d_model)
            I_active: 激活索引 (如果是稀疏模式)
            balance_loss: 平衡损失 (如果是稀疏模式)
        """
        # ============================================================
        # 1. Self-Attention with Pre-Norm
        # ============================================================
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x)
        x = residual + self.dropout(attn_out)
        
        # ============================================================
        # 2. FFN with Pre-Norm
        # ============================================================
        residual = x
        x = self.norm2(x)
        
        if self.mode == 'sparse':
            ffn_out, I_active, balance_loss = self.ffn(x)
        else:
            ffn_out = self.ffn(x)
            I_active = None
            balance_loss = torch.tensor(0.0, device=x.device)
        
        x = residual + self.dropout(ffn_out)
        
        return x, I_active, balance_loss


class ConfigurableTransformer(nn.Module):
    """
    可配置的 Transformer - 支持稀疏/密集 FFN 切换
    
    结构:
        输入 → Embedding → Position Encoding 
        → [Sparse/Dense Transformer Block] × n_layers
        → Pooling → Output
    
    Args:
        vocab_size: 词汇表大小 (或 patch 数)
        d_model: 模型维度
        n_head: 注意力头数
        n_layers: Transformer 层数
        n_h: 稀疏/密集 FFN 的隐层维度
        k: 稀疏模型激活的神经元数 (密集模式忽略)
        mode: 'sparse' 或 'dense'
        max_seq_len: 最大序列长度
        balance_weight: 稀疏模型的平衡损失权重
        bias: 是否使用偏置
        dropout: dropout 率
        device: 设备
        pool_type: 'cls' 或 'mean'
        n_out: 输出维度 (如果是分类任务)
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_head: int,
        n_layers: int,
        n_h: int,
        k: int,
        mode: Literal['sparse', 'dense'] = 'sparse',
        max_seq_len: int = 512,
        balance_weight: float = 0.001,
        bias: bool = True,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
        pool_type: str = 'cls',
        n_out: Optional[int] = None,
        detach_u=False,
    ):
        super().__init__()
        
        self.mode = mode
        self.d_model = d_model
        self.pool_type = pool_type
        self.n_out = n_out
        
        # ============================================================
        # 1. Embedding
        # ============================================================
        self.embed = nn.Embedding(vocab_size, d_model, device=device)
        
        # Position Encoding (可学习)
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_seq_len, d_model, device=device) * 0.02
        )
        
        # ============================================================
        # 2. Transformer Blocks
        # ============================================================
        self.blocks = nn.ModuleList([
            SparseTransformerBlock(
                d_model=d_model,
                n_head=n_head,
                n_h=n_h,
                k=k,
                mode=mode,
                balance_weight=balance_weight,
                bias=bias,
                dropout=dropout,
                device=device,
                detach_u=detach_u,
            ) for _ in range(n_layers)
        ])
        
        # ============================================================
        # 3. Output
        # ============================================================
        self.norm = nn.LayerNorm(d_model, device=device)
        
        if n_out is not None:
            self.head = nn.Linear(d_model, n_out, bias=bias, device=device)
        else:
            self.head = None
        
        # ============================================================
        # 4. CLS token (用于分类)
        # ============================================================
        if pool_type == 'cls':
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model, device=device) * 0.02)
        
        # 记录配置
        self.config = {
            'mode': mode,
            'd_model': d_model,
            'n_head': n_head,
            'n_layers': n_layers,
            'n_h': n_h,
            'k': k,
            'pool_type': pool_type,
            'balance_weight': balance_weight,
            'bias': bias,
            'dropout': dropout,
        }
        
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, seq_len) 如果是分类任务
        
        Returns:
            logits: (batch, n_out) 如果有 n_out
            all_I_active: 所有层的激活索引 (稀疏模式)
            total_balance_loss: 所有层的平衡损失和
        """
        batch, seq_len = x.shape
        
        # ============================================================
        # 1. Embedding + Position
        # ============================================================
        h = self.embed(x) + self.pos_embed[:, :seq_len, :]
        
        # 添加 CLS token
        if self.pool_type == 'cls':
            cls_tokens = self.cls_token.expand(batch, -1, -1)
            h = torch.cat([cls_tokens, h], dim=1)
        
        # ============================================================
        # 2. Transformer Blocks
        # ============================================================
        all_I_active = []
        total_balance_loss = 0.0
        
        for block in self.blocks:
            h, I_active, balance_loss = block(h)
            if I_active is not None:
                all_I_active.append(I_active)
            total_balance_loss += balance_loss
        
        # ============================================================
        # 3. Pooling
        # ============================================================
        h = self.norm(h)
        
        if self.pool_type == 'cls':
            h = h[:, 0, :]  # (batch, d_model)
        elif self.pool_type == 'mean':
            h = h.mean(dim=1)  # (batch, d_model)
        else:
            raise ValueError(f"Unsupported pool_type: {self.pool_type}")
        
        # ============================================================
        # 4. Output Head
        # ============================================================
        if self.head is not None:
            logits = self.head(h)
        else:
            logits = h
        
        return logits, all_I_active, total_balance_loss
    
    def extra_repr(self) -> str:
        return f"mode={self.mode}, d_model={self.d_model}, n_layers={len(self.blocks)}"


# ============================================================
# 便捷创建函数
# ============================================================
def create_sparse_transformer(
    vocab_size: int,
    d_model: int,
    n_head: int,
    n_layers: int,
    n_h: int,
    k: int,
    max_seq_len: int = 512,
    balance_weight: float = 0.001,
    bias: bool = True,
    dropout: float = 0.1,
    device: Optional[torch.device] = None,
    pool_type: str = 'cls',
    n_out: Optional[int] = None,
    detach_u = False
) -> ConfigurableTransformer:
    """创建稀疏 Transformer"""
    return ConfigurableTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=n_h,
        k=k,
        mode='sparse',
        max_seq_len=max_seq_len,
        balance_weight=balance_weight,
        bias=bias,
        dropout=dropout,
        device=device,
        pool_type=pool_type,
        n_out=n_out,
        detach_u=detach_u
    )


def create_dense_transformer(
    vocab_size: int,
    d_model: int,
    n_head: int,
    n_layers: int,
    n_h: int,
    max_seq_len: int = 512,
    bias: bool = True,
    dropout: float = 0.1,
    device: Optional[torch.device] = None,
    pool_type: str = 'cls',
    n_out: Optional[int] = None,
) -> ConfigurableTransformer:
    """创建密集 Transformer"""
    return ConfigurableTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=n_h,
        k=n_h,  # 密集模式下 k 不起作用
        mode='dense',
        max_seq_len=max_seq_len,
        balance_weight=0.0,
        bias=bias,
        dropout=dropout,
        device=device,
        pool_type=pool_type,
        n_out=n_out,
    )