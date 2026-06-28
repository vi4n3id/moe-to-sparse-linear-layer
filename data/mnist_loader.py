import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def read_idx_file(filename):
    """读取 IDX 格式文件"""
    with open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        if magic == 0x00000803:  # 图片文件
            num_images = int.from_bytes(f.read(4), 'big')
            rows = int.from_bytes(f.read(4), 'big')
            cols = int.from_bytes(f.read(4), 'big')
            data = np.fromfile(f, dtype=np.uint8)
            data = data.reshape(num_images, rows * cols)
        elif magic == 0x00000801:  # 标签文件
            num_labels = int.from_bytes(f.read(4), 'big')
            data = np.fromfile(f, dtype=np.uint8)
        else:
            raise ValueError(f"Unknown magic number: {magic}")
        return data


def get_mnist_data(batch_size: int = 128, data_dir: str = '/home/xinxin/code/exp/data/'):
    """从本地 IDX 文件加载 MNIST 数据集"""
    print("正在从本地加载 MNIST 数据...")
    
    files = {
        'train_images': os.path.join(data_dir, 'train-images-idx3-ubyte'),
        'train_labels': os.path.join(data_dir, 'train-labels-idx1-ubyte'),
        'test_images': os.path.join(data_dir, 't10k-images-idx3-ubyte'),
        'test_labels': os.path.join(data_dir, 't10k-labels-idx1-ubyte'),
    }
    
    for name, path in files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到 {name} 文件: {path}")
    
    print("读取训练集...")
    X_train = read_idx_file(files['train_images'])
    y_train = read_idx_file(files['train_labels'])
    
    print("读取测试集...")
    X_test = read_idx_file(files['test_images'])
    y_test = read_idx_file(files['test_labels'])
    
    # 归一化到 [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # 转换为 PyTorch Tensor
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train).long()
    X_test = torch.tensor(X_test)
    y_test = torch.tensor(y_test).long()
    
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print(f"图片维度: {X_train.shape[1]}")
    
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader