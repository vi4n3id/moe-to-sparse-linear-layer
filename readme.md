# Sparse Transformer for CIFAR-100

> 神经元级稀疏激活 Transformer / Neuron-level sparse activation Transformer

---

<details>
<summary><b>📖 中英文双语 / Bilingual (click to expand)</b></summary>

<br>

| 🇬🇧 English | 🇨🇳 中文 |
|------------|---------|
| **Motivation** | **动机** |
| Mixture of Experts (MoE) reduces computational cost through sparse activation, but its routing granularity is coarse—each expert is a relatively large network. This experiment pushes MoE to the extreme: **treating each hidden neuron as an independent "expert"**. The routing problem then reduces to "selecting $K$ neurons out of $N$ candidates". This design transforms MoE into a sparse neural network. | Mixture of Experts (MoE) 通过稀疏激活降低计算成本，但其路由粒度较粗——每个专家是一个较大的网络。本实验将 MoE 推向极致：**将每个隐层神经元视为一个独立的"专家"**，路由问题退化为"从 $N$ 个候选神经元中选出 $K$ 个激活"。这种设计将 MoE 转换为稀疏神经网络。 |
| **Key Challenges** | **核心问题** |
| 1. **How to select $K$ efficiently**: Computing scores for all $N$ neurons requires $O(N)$ complexity. We adopt a **fixed connection + vote accumulation** strategy to reduce complexity to $O(K)$.<br><br>2. **Non-differentiable selection**: The Top-$K$ discrete selection blocks gradient backpropagation. We introduce the **Straight-Through Estimator (STE)** to enable normal training. | 1. **如何高效选 $K$**：直接对 $N$ 个神经元计算得分需要 $O(N)$ 复杂度。本实验采用 **固定连接 + 投票累加** 策略，将复杂度降至 $O(K)$。<br><br>2. **选择操作不可微**：Top-$K$ 离散选择阻断梯度回传。本实验引入 **直通估计器 (STE)**，使路由网络可正常训练。 |
| **Experimental Findings** | **实验发现** |
| On CIFAR-100 classification:<br><br>• **Sparse vs. Full Dense**: Sparse model achieves **comparable performance** while reducing computation to $K/N$<br><br>• **Sparse vs. Small Dense**: Sparse model **outperforms** the small dense model whose params $= K$ neurons<br><br>• **STE Effectiveness**: STE-enabled model outperforms gradient-clipped baseline<br><br>**Core takeaway**: Neuron-level sparse activation preserves model capacity while achieving efficiency. STE is the key enabler. | 在 CIFAR-100 分类任务上：<br><br>• **稀疏 vs 全量密集**：稀疏模型 **性能接近** 全量密集模型，计算量降至 $K/N$<br><br>• **稀疏 vs 小密集**：稀疏模型 **优于** 参数量仅为 $K$ 个神经元的小型密集模型<br><br>• **STE 有效性**：使用 STE 的稀疏模型优于梯度截断的对照组<br><br>**核心结论**：神经元级稀疏激活在保持模型容量的同时实现了计算效率，STE 是关键使能技术。 |

</details>

---

<details>
<summary><b>📁 项目结构 / Project Structure</b></summary>

<br>

```
sparse_transformer/
├── model/
│   ├── __init__.py
│   ├── sparse_fix.py              # 稀疏线性层 / Sparse linear layer
│   ├── dense.py                   # 密集基线 / Dense baseline
│   └── transformer_configurable.py # 可配置 Transformer
├── data/
│   └── cifar100_loader.py         # CIFAR-100 数据加载
├── utils/
│   ├── topk_stats.py              # Top-K 激活统计
│   └── plot_utils.py              # 可视化工具
├── train/
│   └── cifar_transformer.py       # 训练主程序
└── README.md
```

</details>

---

<details>
<summary><b>⚙️ 核心机制 / Core Mechanism</b></summary>

<br>

### 稀疏线性层 / SparseLinearLayer

采用 **固定连接 + 可学习投票权重** 的选择策略：

| Step | Description |
|------|-------------|
| 1. 固定连接模式 | 初始化时构建均匀覆盖的索引矩阵 $\mathbf{M} \in \mathbb{Z}^{n_i \times k}$，每个输入维度固定连接 $k$ 个隐层神经元；同时维护可学习投票权重 $\mathbf{W}_{vote} \in \mathbb{R}^{n_i \times k}$ |
| 2. 投票分数计算 | $u_j = \sum_{i: j \in \mathbf{M}_{i,:}} x_i \cdot (\mathbf{W}_{vote})_{i,j}$ |
| 3. Top-K 选择 | 对 $\mathbf{u}$ 应用 Softmax，选取概率最高的 $k$ 个神经元 |
| 4. 稀疏计算 | 仅对选中的 $k$ 个神经元执行矩阵乘法和 GELU 激活 |

### 直通估计器 / Straight-Through Estimator (STE)

前向正常执行离散选择，反向将梯度直接复制到投票分数 $\mathbf{u}$：

$$
\frac{\partial \mathcal{L}}{\partial u_j} = \frac{\partial \mathcal{L}}{\partial h_j}, \quad \forall j \in \mathcal{I}_{active}
$$

### 负载均衡损失 / Load Balancing Loss

防止表示坍塌，使用频率正则化：

$$
f_j = \frac{1}{B} \sum_{b=1}^{B} \mathbb{I}(j \in \mathcal{I}_{active}^{(b)}), \quad
\mathcal{L}_{balance} = \alpha \cdot n_h \sum_{j=1}^{n_h} f_j^2
$$

总损失：
$$
\mathcal{L}_{total} = \mathcal{L}_{task} + \mathcal{L}_{balance}
$$

</details>

---

<details>
<summary><b>🚀 快速开始 / Quick Start</b></summary>

<br>

### 安装依赖 / Installation

```bash
pip install torch torchvision tqdm matplotlib numpy
```

**要求 Python >= 3.8**

### 训练模型 / Train Models

```bash
python -m train.cifar_transformer
```

自动训练并对比 4 个模型：

| Model | Description |
|-------|-------------|
| **Sparse (detach=True)** | 稀疏模型，梯度截断（对照组，STE 无效） |
| **Sparse (detach=False)** | 稀疏模型，正常梯度回传（实验组，STE 生效） |
| **Dense (small)** | 密集模型，隐层维度 $= k$（参数量等于稀疏激活量） |
| **Dense (large)** | 密集模型，隐层维度 $= n_h$（参数量等于稀疏全量） |

### 默认配置 / Default Config

```python
d_model = 64          # 模型维度
n_head = 4            # 注意力头数
n_layers = 1          # Transformer 层数
n_h = 512             # 候选神经元数
k = 64                # 激活神经元数
batch_size = 256
num_epochs = 20
```

</details>

---

<details>
<summary><b>📘 API 文档 / API Reference</b></summary>

<br>

### SparseLinearLayer

```python
SparseLinearLayer(
    n_i: int,                       # 输入维度
    n_h: int,                       # 候选神经元数
    n_o: int,                       # 输出维度
    k: int,                         # 激活神经元数 (k ≤ n_h)
    balance_weight: float = 0.001,  # 负载均衡损失权重
    bias: bool = True,
    device: Optional[torch.device] = None,
    detach_u: bool = False          # 是否截断投票梯度
)
```

**前向返回 / Forward Returns**：

| 返回值 | 说明 |
|--------|------|
| `y` | 输出 (batch, n_o) 或 (batch, seq_len, n_o) |
| `I_active` | 激活神经元索引 (batch, k) 或 (batch, seq_len, k) |
| `balance_loss` | 负载均衡损失 (scalar) |

### ConfigurableTransformer

创建稀疏 Transformer：

```python
from model.transformer_configurable import create_sparse_transformer

model = create_sparse_transformer(
    vocab_size=64,        # 词汇表大小 / patch 数
    d_model=64,           # 模型维度
    n_head=4,             # 注意力头数
    n_layers=1,           # Transformer 层数
    n_h=512,              # 候选神经元数
    k=64,                 # 激活神经元数
    max_seq_len=64,
    balance_weight=0.001,
    bias=True,
    dropout=0.1,
    device=device,
    pool_type='mean',     # 'cls' 或 'mean'
    n_out=100,            # 分类数
    detach_u=False
)
```

创建密集 Transformer：

```python
from model.transformer_configurable import create_dense_transformer

model = create_dense_transformer(
    vocab_size=64,
    d_model=64,
    n_head=4,
    n_layers=1,
    n_h=512,              # 密集隐层维度
    max_seq_len=64,
    bias=True,
    dropout=0.1,
    device=device,
    pool_type='mean',
    n_out=100
)
```

</details>

---

<details>
<summary><b>📊 输出与结果解读 / Outputs & Interpretation</b></summary>

<br>

### 生成文件 / Generated Files

| 文件 | 说明 |
|------|------|
| `comparison_transformer_cifar100_detach.png` | 对比曲线图 |
| `activation_stats.png` | 激活率、熵、基尼系数变化 |
| `activation_distribution.png` | 最终神经元激活频率分布 |

### 输出指标 / Metrics

| 指标 | 说明 |
|------|------|
| 参数量对比 | 稀疏 vs 密集模型参数量 |
| 最佳准确率 | 验证集最高准确率 |
| Detach 效果 | `detach_u=True` vs `False` 对比 |
| 稀疏 vs 密集 | 最佳稀疏模型与密集模型对比 |
| 激活率 | 被激活神经元占总候选神经元的比例 |
| 熵比率 | 衡量激活分布的均匀程度 |
| 基尼系数 | 衡量激活分布的不均匀程度 |

### 示例输出 / Example Output

```
================================================================
Results Comparison
================================================================

Model                Params        Best Acc      Final Acc     Act%      
---------------------------------------------------------------------------
Sparse(detach=True)  121,856        65.32%        64.87%        42.3%
Sparse(detach=False) 121,856        63.89%        63.12%        38.7%
Dense(small)         131,328        61.45%        60.98%        -
Dense(large)         165,632        68.21%        67.54%        -

🏆 Best Model: Dense(large) with 68.21%

Detach Effect Analysis:
  ✅ detach_u=True is BETTER by 1.43%

Sparse vs Dense Comparison:
  ❌ Sparse(detach=True) < Dense(large): -2.89%
```

> 注：以上为输出格式示例，实际数值以运行为准。

</details>

---

<details>
<summary><b>🔧 自定义实验 / Custom Experiments</b></summary>

<br>

修改 `train/cifar_transformer.py` 中的参数：

```python
# 调整模型规模
d_model = 128
n_layers = 2
n_h = 1024
k = 128

# 调整训练配置
batch_size = 128
num_epochs = 50

# 调整负载均衡权重
balance_weight = 0.005

# 切换池化方式
pool_type = 'mean'  # 或 'cls'
```

</details>

---

<details>
<summary><b>📄 文件说明 / File Descriptions</b></summary>

<br>

| 文件 | 描述 |
|------|------|
| `model/sparse_fix.py` | 稀疏线性层核心实现，包含 `SparseSelectAndCompute` 自定义算子 |
| `model/dense.py` | 密集基线 FFN 层 |
| `model/transformer_configurable.py` | 可配置 Transformer，支持稀疏/密集切换 |
| `train/cifar_transformer.py` | 训练主程序，包含 Patch Embedding 和训练循环 |
| `data/cifar100_loader.py` | CIFAR-100 数据加载器 |
| `utils/topk_stats.py` | Top-K 激活统计计算 |
| `utils/plot_utils.py` | 训练曲线和激活分布可视化 |

</details>

---

## 许可证 / License

[MIT](LICENSE)