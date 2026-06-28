import matplotlib.pyplot as plt
import numpy as np
import torch
import json
import os
from datetime import datetime

# ============================================================
# 全局数据收集器
# ============================================================
_ALL_RESULTS = {
    'metadata': {
        'export_time': None,
        'num_epochs': 0,
    },
    'config': {},
    'models': {},
    'activation_stats': [],
    'activation_distribution': {},
}


def _save_all_results(save_path='all_results.json'):
    """保存所有收集的数据到一个 JSON 文件"""
    _ALL_RESULTS['metadata']['export_time'] = datetime.now().isoformat()
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(_ALL_RESULTS, f, indent=2, ensure_ascii=False)
    print(f"✅ All results saved to '{save_path}'")


def _add_model_results(name, results, params):
    """添加模型结果到全局数据"""
    _ALL_RESULTS['models'][name] = {
        'params': params,
        'best_acc': results.get('best_acc', 0),
        'final_train_acc': results.get('final_train_acc', 0),
        'final_test_acc': results.get('final_test_acc', 0),
        'avg_time_ms': results.get('avg_time', 0) * 1000,
        'train_accs': [float(x) for x in results.get('train_accs', [])],
        'test_accs': [float(x) for x in results.get('test_accs', [])],
        'train_losses': [float(x) for x in results.get('train_losses', [])],
        'test_losses': [float(x) for x in results.get('test_losses', [])],
    }


def _add_activation_stats(stats_list, n_h=None, k=None):
    """添加激活统计到全局数据"""
    _ALL_RESULTS['activation_stats'] = []
    if n_h is not None:
        _ALL_RESULTS['n_h'] = n_h
    if k is not None:
        _ALL_RESULTS['k'] = k
    
    for idx, stats in enumerate(stats_list):
        _ALL_RESULTS['activation_stats'].append({
            'epoch': idx + 1,
            'activation_rate': stats.get('activation_rate', 0),
            'activated_count': stats.get('activated_count', 0),
            'freq_mean': stats.get('freq_mean', 0),
            'freq_std': stats.get('freq_std', 0),
            'entropy_ratio': stats.get('entropy_ratio', 0),
            'gini': stats.get('gini', 0),
        })


def _add_activation_distribution(freq, n_h, k=None):
    """添加激活分布到全局数据"""
    if torch.is_tensor(freq):
        freq_np = freq.cpu().numpy()
    else:
        freq_np = np.array(freq)
    
    active_count = (freq_np > 0).sum()
    
    _ALL_RESULTS['activation_distribution'] = {
        'n_h': n_h,
        'k': k,
        'active_count': int(active_count),
        'activation_rate': active_count / n_h * 100,
        'mean': float(freq_np.mean()),
        'std': float(freq_np.std()),
        'min': float(freq_np.min()),
        'max': float(freq_np.max()),
        'values': [float(x) for x in freq_np.tolist()],
    }


def set_config(config):
    """设置配置信息"""
    _ALL_RESULTS['config'] = config


def set_num_epochs(num_epochs):
    """设置训练轮数"""
    _ALL_RESULTS['metadata']['num_epochs'] = num_epochs


def export_all_results(save_path='all_results.json'):
    """导出所有结果到 JSON"""
    _save_all_results(save_path)


# ============================================================
# 绘图函数
# ============================================================

def plot_curves(results_dict, params_dict, save_path='comparison.png', 
                config=None, export_json=True):
    """
    Plot training curves for multiple models
    
    Args:
        results_dict: dict of results, each containing 'train_accs', 'test_accs', 'train_losses', 'test_losses'
        params_dict: dict of parameter counts
        save_path: path to save the figure
        config: config dict to include in JSON
        export_json: whether to export JSON
    """
    # 保存配置
    if config:
        set_config(config)
    
    # 保存模型结果
    for name, results in results_dict.items():
        _add_model_results(name, results, params_dict.get(name, 0))
        _ALL_RESULTS['metadata']['num_epochs'] = len(results.get('train_accs', []))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = range(1, len(list(results_dict.values())[0]['train_accs']) + 1)
    
    # 1. Training Accuracy
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[0, 0].plot(epochs, results_dict[name]['train_accs'], color, label=name, linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Training Accuracy')
    axes[0, 0].set_title('Training Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Test Accuracy
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[0, 1].plot(epochs, results_dict[name]['test_accs'], color, label=name, linewidth=2)
        best_acc = results_dict[name]['best_acc']
        axes[0, 1].axhline(y=best_acc, color=color, linestyle='--', alpha=0.3)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Test Accuracy')
    axes[0, 1].set_title('Test Accuracy (dashed = best)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Training Loss
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[1, 0].plot(epochs, results_dict[name]['train_losses'], color, label=name, linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Training Loss')
    axes[1, 0].set_title('Training Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Test Loss
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[1, 1].plot(epochs, results_dict[name]['test_losses'], color, label=name, linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Test Loss')
    axes[1, 1].set_title('Test Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    info_text = "Model Parameters: " + ", ".join([f"{name}={params_dict[name]:,}" for name in results_dict.keys()])
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure saved to '{save_path}'")
    plt.show()
    
    if export_json:
        export_all_results('all_results.json')


def plot_simple(results_dict, params_dict, save_path='comparison_simple.png',
                config=None, export_json=True):
    """
    Simple 2-panel plot: Test Accuracy and Training Loss
    """
    if config:
        set_config(config)
    
    for name, results in results_dict.items():
        _add_model_results(name, results, params_dict.get(name, 0))
        _ALL_RESULTS['metadata']['num_epochs'] = len(results.get('train_accs', []))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(list(results_dict.values())[0]['train_accs']) + 1)
    
    # Test Accuracy
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[0].plot(epochs, results_dict[name]['test_accs'], color, label=name, linewidth=2)
        best_acc = results_dict[name]['best_acc']
        axes[0].axhline(y=best_acc, color=color, linestyle='--', alpha=0.3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Test Accuracy')
    axes[0].set_title('Test Accuracy (dashed = best)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Training Loss
    for idx, (name, color) in enumerate(zip(results_dict.keys(), colors)):
        axes[1].plot(epochs, results_dict[name]['train_losses'], color, label=name, linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Training Loss')
    axes[1].set_title('Training Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    info_text = "Params: " + ", ".join([f"{name}={params_dict[name]:,}" for name in results_dict.keys()])
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure saved to '{save_path}'")
    plt.show()
    
    if export_json:
        export_all_results('all_results.json')


def plot_activation_stats(activation_stats, save_path='activation_stats.png',
                          config=None, n_h=None, k=None, export_json=True):
    """
    Plot activation statistics over epochs
    """
    if not activation_stats:
        print("No activation stats to plot")
        return
    
    if config:
        set_config(config)
    
    _add_activation_stats(activation_stats, n_h, k)
    
    epochs = range(1, len(activation_stats) + 1)
    
    activation_rates = [s['activation_rate'] for s in activation_stats]
    entropy_ratios = [s['entropy_ratio'] for s in activation_stats]
    ginis = [s['gini'] for s in activation_stats]
    freq_means = [s['freq_mean'] for s in activation_stats]
    freq_stds = [s['freq_std'] for s in activation_stats]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # 1. Activation Rate
    axes[0, 0].plot(epochs, activation_rates, 'b-', linewidth=2, marker='o', markersize=4)
    axes[0, 0].fill_between(epochs, activation_rates, alpha=0.2)
    axes[0, 0].axhline(y=50, color='r', linestyle='--', alpha=0.5, label='50%')
    axes[0, 0].axhline(y=80, color='g', linestyle='--', alpha=0.5, label='80%')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Activation Rate (%)')
    axes[0, 0].set_title('Neuron Coverage')
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Entropy Ratio
    axes[0, 1].plot(epochs, entropy_ratios, 'g-', linewidth=2, marker='s', markersize=4)
    axes[0, 1].fill_between(epochs, entropy_ratios, alpha=0.2)
    axes[0, 1].axhline(y=0.7, color='r', linestyle='--', alpha=0.5, label='0.7 (good)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Entropy Ratio')
    axes[0, 1].set_title('Selection Uniformity')
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Gini Coefficient
    axes[0, 2].plot(epochs, ginis, 'r-', linewidth=2, marker='^', markersize=4)
    axes[0, 2].fill_between(epochs, ginis, alpha=0.2)
    axes[0, 2].axhline(y=0.3, color='g', linestyle='--', alpha=0.5, label='0.3 (good)')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Gini Coefficient')
    axes[0, 2].set_title('Concentration (lower = better)')
    axes[0, 2].set_ylim(0, 1.05)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Frequency Mean
    axes[1, 0].plot(epochs, freq_means, 'c-', linewidth=2, marker='d', markersize=4)
    axes[1, 0].fill_between(epochs, freq_means, alpha=0.2)
    if n_h is not None and k is not None:
        expected_mean = k / n_h
        axes[1, 0].axhline(y=expected_mean, color='r', linestyle='--', alpha=0.5, 
                          label=f'Expected: {expected_mean:.3f}')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Frequency Mean')
    axes[1, 0].set_title('Average Activation Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Frequency Std
    axes[1, 1].plot(epochs, freq_stds, 'm-', linewidth=2, marker='p', markersize=4)
    axes[1, 1].fill_between(epochs, freq_stds, alpha=0.2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Frequency Std')
    axes[1, 1].set_title('Activation Variance (lower = more uniform)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Summary
    axes[1, 2].axis('off')
    summary_text = (
        f"Summary\n"
        f"{'='*30}\n"
        f"Final Activation Rate: {activation_rates[-1]:.1f}%\n"
        f"Final Entropy Ratio: {entropy_ratios[-1]:.3f}\n"
        f"Final Gini: {ginis[-1]:.3f}\n"
        f"Final Freq Mean: {freq_means[-1]:.4f}\n"
        f"Final Freq Std: {freq_stds[-1]:.4f}\n"
        f"\n"
        f"Change over training:\n"
        f"Act Rate: {activation_rates[-1] - activation_rates[0]:+.1f}%\n"
        f"Entropy: {entropy_ratios[-1] - entropy_ratios[0]:+.3f}\n"
        f"Gini: {ginis[-1] - ginis[0]:+.3f}"
    )
    axes[1, 2].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Activation stats saved to '{save_path}'")
    plt.show()
    
    if export_json:
        export_all_results('all_results.json')


def plot_activation_distribution(freq, n_h, k=None, save_path='activation_distribution.png',
                                 config=None, export_json=True):
    """
    Plot neuron activation frequency distribution
    """
    if config:
        set_config(config)
    
    _add_activation_distribution(freq, n_h, k)
    
    if torch.is_tensor(freq):
        freq_np = freq.cpu().numpy()
    else:
        freq_np = np.array(freq)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 1. Histogram
    freq_nonzero = freq_np[freq_np > 0]
    axes[0].hist(freq_nonzero, bins=20, alpha=0.7, color='blue', edgecolor='black')
    if len(freq_nonzero) > 0:
        axes[0].axvline(x=freq_np.mean(), color='red', linestyle='--', 
                       label=f'Mean: {freq_np.mean():.4f}')
        axes[0].axvline(x=np.median(freq_nonzero), color='green', linestyle='--', 
                       label=f'Median: {np.median(freq_nonzero):.4f}')
    axes[0].set_xlabel('Activation Frequency')
    axes[0].set_ylabel('Number of Neurons')
    axes[0].set_title(f'Frequency Distribution ({n_h} neurons, {(freq_np > 0).sum()} active)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Sorted distribution
    sorted_freq = np.sort(freq_np)[::-1]
    colors = ['green' if v > 0 else 'red' for v in sorted_freq]
    axes[1].bar(range(len(sorted_freq)), sorted_freq, color=colors, alpha=0.7)
    axes[1].axhline(y=freq_np.mean(), color='blue', linestyle='--', 
                   label=f'Mean: {freq_np.mean():.4f}')
    if k is not None:
        expected = k / n_h
        axes[1].axhline(y=expected, color='orange', linestyle='-.', 
                       label=f'Expected: {expected:.4f}')
    axes[1].set_xlabel('Neuron Index (sorted)')
    axes[1].set_ylabel('Activation Frequency')
    axes[1].set_title('Sorted Activation Frequencies')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    active_count = (freq_np > 0).sum()
    info_text = f"Active: {active_count}/{n_h} ({active_count/n_h*100:.1f}%)"
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Activation distribution saved to '{save_path}'")
    plt.show()
    
    if export_json:
        export_all_results('all_results.json')


def export_results_to_json(save_path='all_results.json'):
    """
    手动导出所有结果到 JSON（如果自动导出被禁用）
    """
    export_all_results(save_path)


def reset_results():
    """
    重置所有收集的数据（用于多个实验）
    """
    global _ALL_RESULTS
    _ALL_RESULTS = {
        'metadata': {'export_time': None, 'num_epochs': 0},
        'config': {},
        'models': {},
        'activation_stats': [],
        'activation_distribution': {},
    }
    print("🔄 Results reset")