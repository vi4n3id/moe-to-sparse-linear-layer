import torch
import numpy as np

def compute_topk_stats(I_active, n_h):
    """
    计算 Top-k 选择的统计信息 - 优化版本
    
    Args:
        I_active: (total_samples, k) 所有样本激活的神经元索引
        n_h: 总神经元数
    
    Returns:
        dict: 统计信息
    """
    batch_size = I_active.shape[0]
    k = I_active.shape[1]
    device = I_active.device
    
    # ============================================================
    # 1. 统计频率 - 使用 scatter_add_ 向量化
    # ============================================================
    freq = torch.zeros(n_h, device=device)
    # 展平索引并统计
    flat_idx = I_active.reshape(-1)  # (batch_size * k,)
    ones = torch.ones_like(flat_idx, dtype=torch.float32)
    freq.scatter_add_(dim=0, index=flat_idx, src=ones)
    f = freq / batch_size  # 归一化到 [0, 1]
    
    # ============================================================
    # 2. 活跃神经元覆盖率
    # ============================================================
    activated_mask = f > 0
    activated_count = activated_mask.sum().item()
    activation_rate = activated_count / n_h * 100
    
    # ============================================================
    # 3. 频率分布统计
    # ============================================================
    freq_mean = f.mean().item()
    freq_std = f.std().item()
    
    # ============================================================
    # 4. 熵（衡量均匀度）- 向量化
    # ============================================================
    f_nonzero = f[f > 0]
    if len(f_nonzero) > 0:
        p_dist = f_nonzero / f_nonzero.sum()
        # 使用 torch 的向量化运算
        entropy = -(p_dist * torch.log(p_dist + 1e-8)).sum().item()
        max_entropy = np.log(len(f_nonzero))
        entropy_ratio = entropy / max_entropy if max_entropy > 0 else 0
    else:
        entropy_ratio = 0
    
    # ============================================================
    # 5. Gini 系数 - 使用向量化公式 (O(n_h) 替代 O(n_h²))
    # ============================================================
    # Gini = (2 * sum(i * sorted_freq[i]) / (n * sum(freq))) - (n + 1) / n
    # 参考: https://en.wikipedia.org/wiki/Gini_coefficient
    if f.sum() > 0 and n_h > 1:
        sorted_freq, _ = torch.sort(f)
        n = len(sorted_freq)
        # 向量化计算 Gini
        indices = torch.arange(1, n + 1, device=device, dtype=torch.float32)
        gini = (2 * (indices * sorted_freq).sum() / (n * f.sum())) - (n + 1) / n
        gini = gini.item()
    else:
        gini = 0.0
    
    stats = {
        'activated_count': activated_count,
        'activation_rate': activation_rate,
        'freq_mean': freq_mean,
        'freq_std': freq_std,
        'entropy_ratio': entropy_ratio,
        'gini': gini,
    }
    
    return stats


def compute_topk_stats_lightweight(I_active, n_h):
    """
    轻量级版本 - 只计算最核心的指标，速度更快
    
    Args:
        I_active: (total_samples, k) 所有样本激活的神经元索引
        n_h: 总神经元数
    
    Returns:
        dict: 统计信息
    """
    batch_size = I_active.shape[0]
    device = I_active.device
    
    # 使用 scatter_add_ 统计频率
    freq = torch.zeros(n_h, device=device)
    flat_idx = I_active.reshape(-1)
    ones = torch.ones_like(flat_idx, dtype=torch.float32)
    freq.scatter_add_(dim=0, index=flat_idx, src=ones)
    f = freq / batch_size
    
    # 核心指标
    activated_count = (f > 0).sum().item()
    activation_rate = activated_count / n_h * 100
    freq_mean = f.mean().item()
    freq_std = f.std().item()
    
    # 快速熵计算
    f_nonzero = f[f > 0]
    if len(f_nonzero) > 0:
        p_dist = f_nonzero / f_nonzero.sum()
        entropy = -(p_dist * torch.log(p_dist + 1e-8)).sum().item()
        max_entropy = np.log(len(f_nonzero))
        entropy_ratio = entropy / max_entropy if max_entropy > 0 else 0
    else:
        entropy_ratio = 0
    
    return {
        'activation_rate': activation_rate,
        'activated_count': activated_count,
        'freq_mean': freq_mean,
        'freq_std': freq_std,
        'entropy_ratio': entropy_ratio,
    }