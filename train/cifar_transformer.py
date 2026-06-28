import sys
import os
from pathlib import Path

# 添加项目根目录到 sys.path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from tqdm import tqdm

from model.transformer_configurable import create_sparse_transformer, create_dense_transformer
from data.cifar100_loader import get_cifar100_data
from utils.topk_stats import compute_topk_stats
from utils.plot_utils import plot_curves, plot_simple, plot_activation_stats, plot_activation_distribution


# ============================================================
# Patch Embedding for CIFAR-100
# ============================================================
class PatchEmbedding(nn.Module):
    """将 CIFAR-100 图像分割成 patches"""
    def __init__(self, image_size=32, patch_size=4, d_model=256):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.d_model = d_model
        
        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x):
        batch = x.shape[0]
        
        # 如果输入是展平的 (batch, 3072)，重塑为图像
        if x.dim() == 2 and x.shape[1] == 3072:
            x = x.view(batch, 3, 32, 32)
        
        # (batch, d_model, num_patches_h, num_patches_w)
        x = self.proj(x)
        # (batch, d_model, num_patches)
        x = x.flatten(2)
        # (batch, num_patches, d_model)
        x = x.transpose(1, 2)
        
        return x

class TransformerClassifier(nn.Module):
    def __init__(self, transformer, image_size=32, patch_size=4, d_model=256):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, d_model)
        self.transformer = transformer
        self.d_model = d_model
        self.num_patches = (image_size // patch_size) ** 2
        
    def forward(self, x):
        patches = self.patch_embed(x)  # (batch, num_patches, d_model)
        
        # 直接使用 transformer 的 pos_embed 和 blocks
        h = patches + self.transformer.pos_embed[:, :self.num_patches, :]
        
        all_I_active = []
        total_balance_loss = 0.0
        
        for block in self.transformer.blocks:
            h, I_active, balance_loss = block(h)
            if I_active is not None:
                all_I_active.append(I_active)
            total_balance_loss += balance_loss
        
        h = self.transformer.norm(h)
        h = h.mean(dim=1)  # mean pooling
        
        logits = self.transformer.head(h)
        
        return logits, all_I_active, total_balance_loss
    
    def update_sorted_lists(self):
        for block in self.transformer.blocks:
            if hasattr(block.ffn, 'update_sorted_lists'):
                block.ffn.update_sorted_lists()


# ============================================================
# 训练函数
# ============================================================
def train_epoch(model, train_loader, optimizer, device, is_sparse=False, epoch=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    desc = f"Epoch {epoch+1}" if epoch is not None else "Training"
    pbar = tqdm(train_loader, desc=desc, leave=False, ncols=80)
    
    for data, target in pbar:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        
        if is_sparse:
            output, I_active, balance_loss = model(data)
            loss = F.cross_entropy(output, target) + balance_loss
        else:
            output, _, _ = model(data)
            loss = F.cross_entropy(output, target)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        if is_sparse:
            model.update_sorted_lists()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)
        
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{correct/total:.4f}'
        })
    
    return total_loss / len(train_loader), correct / total

def evaluate(model, test_loader, device, is_sparse=False, collect_stats=False, n_h=None):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    # 用于收集激活统计
    all_I_active = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            if is_sparse:
                output, I_active, balance_loss = model(data)
                # 收集激活信息
                if collect_stats and I_active:
                    # 如果是列表，取最后一层
                    if isinstance(I_active, list):
                        last_I_active = I_active[-1]
                        if last_I_active is not None:
                            all_I_active.append(last_I_active)
                    else:
                        all_I_active.append(I_active)
            else:
                output, _, _ = model(data)
            
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    
    test_loss /= total
    accuracy = correct / total
    
    # 计算激活统计
    stats = None
    if collect_stats and is_sparse and n_h is not None and all_I_active:
        # all_I_active 已经是 list of tensors，直接 cat
        I_active_all = torch.cat(all_I_active, dim=0)
        stats = compute_topk_stats(I_active_all, n_h)
    
    return test_loss, accuracy, stats

def train_model(model, train_loader, test_loader, device, num_epochs, is_sparse=False, model_name="Model", n_h=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_acc = 0.0
    results = {
        'train_accs': [], 
        'test_accs': [], 
        'train_losses': [], 
        'test_losses': [],
        'activation_stats': []
    }
    times = []
    
    epoch_pbar = tqdm(range(num_epochs), desc=f"{model_name} Training", ncols=90)
    
    for epoch in epoch_pbar:
        start_time = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, is_sparse, epoch)
        
        test_loss, test_acc, stats = evaluate(
            model, test_loader, device, is_sparse, 
            collect_stats=(is_sparse and n_h is not None), 
            n_h=n_h
        )
        
        scheduler.step()
        times.append(time.time() - start_time)
        
        results['train_accs'].append(train_acc)
        results['test_accs'].append(test_acc)
        results['train_losses'].append(train_loss)
        results['test_losses'].append(test_loss)
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        postfix = {
            'Train Loss': f'{train_loss:.4f}',
            'Train Acc': f'{train_acc*100:.2f}%',
            'Test Acc': f'{test_acc*100:.2f}%'
        }
        if stats is not None:
            results['activation_stats'].append(stats)
            postfix['Act%'] = f'{stats["activation_rate"]:.1f}%'
        epoch_pbar.set_postfix(postfix)
    
    results['best_acc'] = best_acc
    results['final_train_acc'] = results['train_accs'][-1]
    results['final_test_acc'] = results['test_accs'][-1]
    results['avg_time'] = sum(times) / len(times)
    
    return results


# ============================================================
# 打印结果
# ============================================================
def print_results(results_dict, params_dict):
    print("\n" + "=" * 60)
    print("Results Comparison")
    print("=" * 60)
    
    print(f"\n{'Model':<20} {'Params':<14} {'Best Acc':<14} {'Final Acc':<14} {'Act%':<10}")
    print("-" * 75)
    for name in results_dict:
        act_rate = ""
        if 'activation_stats' in results_dict[name] and results_dict[name]['activation_stats']:
            act_rate = f"{results_dict[name]['activation_stats'][-1]['activation_rate']:.1f}%"
        print(f"{name:<20} {params_dict[name]:<14,} {results_dict[name]['best_acc']*100:.2f}%{'':<8} {results_dict[name]['final_test_acc']*100:.2f}%{'':<6} {act_rate}")
    
    # 找出最佳模型
    best_name = max(results_dict.keys(), key=lambda x: results_dict[x]['best_acc'])
    best_acc = results_dict[best_name]['best_acc']
    print("\n" + "-" * 75)
    print(f"🏆 Best Model: {best_name} with {best_acc*100:.2f}%")
    
    for name in results_dict:
        if name != best_name:
            improve = (results_dict[name]['best_acc'] - best_acc) / best_acc * 100
            print(f"{name} vs {best_name}: {improve:+.2f}%")


# ============================================================
# 激活分析
# ============================================================
def analyze_activations(model, test_loader, device, n_h):
    model.eval()
    with torch.no_grad():
        data, _ = next(iter(test_loader))
        data = data.to(device)
        _, I_active, _ = model(data)
        
        if I_active:
            if isinstance(I_active, list) and I_active:
                I_active = I_active[-1]
            
            if isinstance(I_active, torch.Tensor):
                freq = torch.zeros(n_h, device=device)
                for b in range(data.size(0)):
                    for idx in I_active[b]:
                        freq[idx] += 1
                f = freq / data.size(0)
                
                print(f"  Activated neurons: {(f > 0).sum().item()}/{n_h} ({((f > 0).sum().item()/n_h)*100:.1f}%)")
                print(f"  Frequency mean: {f.mean().item():.4f}, std: {f.std().item():.4f}")
                print(f"  Frequency range: [{f.min().item():.4f}, {f.max().item():.4f}]")
                return f
    
    return None


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print("=" * 60)
    
    # ============================================================
    # 参数设置
    # ============================================================
    image_size = 32
    patch_size = 4
    num_patches = (image_size // patch_size) ** 2
    vocab_size = num_patches
    
    d_model = 64
    n_head = 4
    n_layers = 1
    n_h = 512
    k = 64
    n_out = 100
    batch_size = 256
    num_epochs = 20
    
    # ============================================================
    # 加载数据
    # ============================================================
    print("\nLoading CIFAR-100 data...")
    train_loader, test_loader, class_names = get_cifar100_data(
        batch_size=batch_size,
        data_dir='/home/xinxin/code/exp/data'
    )
    print(f"Train: {len(train_loader.dataset):,}, Test: {len(test_loader.dataset):,}")
    print(f"Classes: {len(class_names)}")
    print(f"Image: {image_size}x{image_size}, Patch: {patch_size}x{patch_size}, Patches: {num_patches}")
    print(f"Transformer: d_model={d_model}, n_head={n_head}, n_layers={n_layers}")
    print(f"Sparse FFN: n_h={n_h}, k={k}")
    
    # ============================================================
    # 创建模型
    # ============================================================
    print("\n" + "=" * 60)
    print("Creating Models")
    print("=" * 60)
    
    # 🔬 1. Sparse with detach_u=True
    print("\n[1/4] Creating Sparse (detach_u=True)...")
    sparse_detach_transformer = create_sparse_transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=n_h,
        k=k,
        max_seq_len=num_patches,
        balance_weight=0.01,
        bias=True,
        dropout=0.1,
        device=device,
        pool_type='mean',
        n_out=n_out,
        detach_u=True,  # 🔬 detach实验
    )
    sparse_detach_model = TransformerClassifier(
        sparse_detach_transformer,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model
    ).to(device)
    
    # 🔬 2. Sparse with detach_u=False (正常训练)
    print("\n[2/4] Creating Sparse (detach_u=False)...")
    sparse_normal_transformer = create_sparse_transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=n_h,
        k=k,
        max_seq_len=num_patches,
        balance_weight=0.01,
        bias=True,
        dropout=0.1,
        device=device,
        pool_type='mean',
        n_out=n_out,
        detach_u=False,  # 🔬 正常训练
    )
    sparse_normal_model = TransformerClassifier(
        sparse_normal_transformer,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model
    ).to(device)
    
    # 3. Dense (small)
    print("\n[3/4] Creating Dense (small)...")
    dense_transformer_small = create_dense_transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=k,  # 64
        max_seq_len=num_patches,
        bias=True,
        dropout=0.1,
        device=device,
        pool_type='mean',
        n_out=n_out,
    )
    dense_model_small = TransformerClassifier(
        dense_transformer_small,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model
    ).to(device)
    
    # 4. Dense (large)
    print("\n[4/4] Creating Dense (large)...")
    dense_transformer_large = create_dense_transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_head=n_head,
        n_layers=n_layers,
        n_h=n_h,  # 256
        max_seq_len=num_patches,
        bias=True,
        dropout=0.1,
        device=device,
        pool_type='mean',
        n_out=n_out,
    )
    dense_model_large = TransformerClassifier(
        dense_transformer_large,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model
    ).to(device)
    
    # 计算参数量
    sparse_detach_params = sum(p.numel() for p in sparse_detach_model.parameters())
    sparse_normal_params = sum(p.numel() for p in sparse_normal_model.parameters())
    dense_small_params = sum(p.numel() for p in dense_model_small.parameters())
    dense_large_params = sum(p.numel() for p in dense_model_large.parameters())
    
    print("\n" + "=" * 60)
    print("Model Parameters Summary")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Params':<15} {'vs Dense(small)':<15}")
    print("-" * 55)
    print(f"{'Sparse (detach=True)':<20} {sparse_detach_params:>12,}  {sparse_detach_params/dense_small_params:>6.2f}x")
    print(f"{'Sparse (detach=False)':<20} {sparse_normal_params:>12,}  {sparse_normal_params/dense_small_params:>6.2f}x")
    print(f"{'Dense (small)':<20} {dense_small_params:>12,}  {'1.00':>6}x")
    print(f"{'Dense (large)':<20} {dense_large_params:>12,}  {dense_large_params/dense_small_params:>6.2f}x")
    
    # ============================================================
    # 训练
    # ============================================================
    print("\n" + "=" * 60)
    print("Training 4 Models")
    print("=" * 60)
    
    results = {}
    params = {
        'Sparse(detach=True)': sparse_detach_params,
        'Sparse(detach=False)': sparse_normal_params,
        'Dense(small)': dense_small_params,
        'Dense(large)': dense_large_params,
    }
    
    # 训练 Sparse (detach=True)
    print("\n" + "=" * 60)
    print("Training [1/4] Sparse Transformer (detach_u=True)")
    print("=" * 60)
    sparse_detach_results = train_model(
        sparse_detach_model, train_loader, test_loader, device, num_epochs, 
        is_sparse=True, model_name="Sparse(detach=True)", n_h=n_h
    )
    results['Sparse(detach=True)'] = sparse_detach_results
    
    # 训练 Sparse (detach=False)
    print("\n" + "=" * 60)
    print("Training [2/4] Sparse Transformer (detach_u=False)")
    print("=" * 60)
    sparse_normal_results = train_model(
        sparse_normal_model, train_loader, test_loader, device, num_epochs, 
        is_sparse=True, model_name="Sparse(detach=False)", n_h=n_h
    )
    results['Sparse(detach=False)'] = sparse_normal_results
    
    # 训练 Dense (small)
    print("\n" + "=" * 60)
    print("Training [3/4] Dense Transformer (small)")
    print("=" * 60)
    dense_small_results = train_model(
        dense_model_small, train_loader, test_loader, device, num_epochs, 
        is_sparse=False, model_name="Dense(small)"
    )
    results['Dense(small)'] = dense_small_results
    
    # 训练 Dense (large)
    print("\n" + "=" * 60)
    print("Training [4/4] Dense Transformer (large)")
    print("=" * 60)
    dense_large_results = train_model(
        dense_model_large, train_loader, test_loader, device, num_epochs, 
        is_sparse=False, model_name="Dense(large)"
    )
    results['Dense(large)'] = dense_large_results
    
    # ============================================================
    # 结果
    # ============================================================
    print_results(results, params)
    
    # ============================================================
    # 绘制曲线
    # ============================================================
    print("\n" + "=" * 60)
    print("Plotting Curves")
    print("=" * 60)
    plot_curves(results, params, save_path='comparison_transformer_cifar100_detach.png')
    
    # ============================================================
    # 激活统计 (只对稀疏模型)
    # ============================================================
    print("\n" + "=" * 60)
    print("Activation Statistics for Sparse Models")
    print("=" * 60)
    
    for name, result in results.items():
        if 'activation_stats' in result and result['activation_stats']:
            print(f"\n{name}:")
            stats = result['activation_stats']
            print(f"  Initial activation rate: {stats[0]['activation_rate']:.1f}%")
            print(f"  Final activation rate: {stats[-1]['activation_rate']:.1f}%")
            print(f"  Change: {stats[-1]['activation_rate'] - stats[0]['activation_rate']:+.1f}%")
            print(f"  Final entropy ratio: {stats[-1]['entropy_ratio']:.3f}")
            print(f"  Final gini: {stats[-1]['gini']:.3f}")
            
            # 绘制激活统计
            plot_activation_stats(
                stats, 
                save_path=f'activation_stats_{name.replace("(", "").replace(")", "").replace("=", "_")}.png'
            )
    
    # ============================================================
    # 激活分析
    # ============================================================
    print("\n" + "=" * 60)
    print("Sparse Model Activation Analysis")
    print("=" * 60)
    
    for name, model in [('Sparse(detach=True)', sparse_detach_model), 
                        ('Sparse(detach=False)', sparse_normal_model)]:
        print(f"\n{name}:")
        final_freq = analyze_activations(model, test_loader, device, n_h)
        
        if final_freq is not None:
            plot_activation_distribution(
                final_freq, n_h, k=k, 
                save_path=f'activation_distribution_{name.replace("(", "").replace(")", "").replace("=", "_")}.png'
            )
    
    # ============================================================
    # 保存模型
    # ============================================================
    print("\n" + "=" * 60)
    print("Saving Models")
    print("=" * 60)
    
    # torch.save({
    #     'sparse_detach_state': sparse_detach_model.state_dict(),
    #     'sparse_normal_state': sparse_normal_model.state_dict(),
    #     'dense_small_state': dense_model_small.state_dict(),
    #     'dense_large_state': dense_model_large.state_dict(),
    #     'sparse_detach_best_acc': results['Sparse(detach=True)']['best_acc'],
    #     'sparse_normal_best_acc': results['Sparse(detach=False)']['best_acc'],
    #     'dense_small_best_acc': results['Dense(small)']['best_acc'],
    #     'dense_large_best_acc': results['Dense(large)']['best_acc'],
    #     'sparse_detach_activation_stats': results['Sparse(detach=True)'].get('activation_stats', []),
    #     'sparse_normal_activation_stats': results['Sparse(detach=False)'].get('activation_stats', []),
    #     'config': {
    #         'd_model': d_model,
    #         'n_head': n_head,
    #         'n_layers': n_layers,
    #         'n_h': n_h,
    #         'k': k,
    #         'num_epochs': num_epochs,
    #     }
    # }, 'transformer_cifar100_detach_experiment.pth')
    # print("✅ Saved to 'transformer_cifar100_detach_experiment.pth'")
    
    # ============================================================
    # 最终总结
    # ============================================================
    print("\n" + "=" * 60)
    print("FINAL SUMMARY - Detach Experiment")
    print("=" * 60)
    
    # 按准确率排序
    sorted_results = sorted(results.items(), key=lambda x: x[1]['best_acc'], reverse=True)
    
    print(f"\n{'Rank':<6} {'Model':<20} {'Best Acc':<12} {'Params':<12}")
    print("-" * 55)
    for rank, (name, result) in enumerate(sorted_results, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}."
        print(f"{medal:<6} {name:<20} {result['best_acc']*100:>6.2f}%    {params[name]:>10,}")
    
    # Detach对比
    print("\n" + "-" * 55)
    print("Detach Effect Analysis:")
    detach_acc = results['Sparse(detach=True)']['best_acc']
    normal_acc = results['Sparse(detach=False)']['best_acc']
    diff = (detach_acc - normal_acc) * 100
    if diff > 0:
        print(f"  ✅ detach_u=True is BETTER by {diff:.2f}%")
        print(f"     (Sparse with detach outperforms normal training)")
    elif diff < 0:
        print(f"  ❌ detach_u=True is WORSE by {abs(diff):.2f}%")
        print(f"     (Normal training with gradient flow is better)")
    else:
        print(f"  ➖ No difference (detach has no effect)")
    
    # 稀疏 vs 密集
    print("\nSparse vs Dense Comparison:")
    best_sparse_name = max(['Sparse(detach=True)', 'Sparse(detach=False)'], 
                          key=lambda x: results[x]['best_acc'])
    best_sparse_acc = results[best_sparse_name]['best_acc']
    
    for dense_name in ['Dense(small)', 'Dense(large)']:
        dense_acc = results[dense_name]['best_acc']
        diff = (best_sparse_acc - dense_acc) * 100
        if diff > 0:
            print(f"  ✅ {best_sparse_name} > {dense_name}: +{diff:.2f}%")
        else:
            print(f"  ❌ {best_sparse_name} < {dense_name}: {diff:.2f}%")
    
    print("\n" + "=" * 60)
    print("Experiment Complete!")
    print("=" * 60)