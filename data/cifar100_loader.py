import torch
import pickle
import numpy as np
import os
from torch.utils.data import DataLoader, TensorDataset


def load_cifar100_batch(file_path):
    """读取 CIFAR-100 的单个 batch 文件"""
    with open(file_path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    return batch


def get_cifar100_data(batch_size=128, data_dir='./data'):
    """
    从本地 pickle 文件加载 CIFAR-100，不依赖 torchvision
    
    CIFAR-100:
    - 100 个类别
    - 32x32 彩色图像 (3通道)
    - 训练: 50,000, 测试: 10,000
    """
    print("正在加载 CIFAR-100 数据...")
    
    # 确保目录存在
    cifar_dir = os.path.join(data_dir, 'cifar-100-python')
    if not os.path.exists(cifar_dir):
        # 如果解压后的目录不存在，尝试从 tar.gz 解压
        tar_path = os.path.join(data_dir, 'cifar-100-python.tar.gz')
        if os.path.exists(tar_path):
            print("解压 cifar-100-python.tar.gz...")
            import tarfile
            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(path=data_dir)
    
    # 加载训练数据
    train_file = os.path.join(cifar_dir, 'train')
    test_file = os.path.join(cifar_dir, 'test')
    meta_file = os.path.join(cifar_dir, 'meta')
    
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"找不到训练文件: {train_file}")
    
    print("读取训练集...")
    train_batch = load_cifar100_batch(train_file)
    
    print("读取测试集...")
    test_batch = load_cifar100_batch(test_file)
    
    # 提取数据
    X_train = train_batch[b'data']  # (50000, 3072)
    y_train = train_batch[b'fine_labels']  # (50000,)
    
    X_test = test_batch[b'data']  # (10000, 3072)
    y_test = test_batch[b'fine_labels']  # (10000,)
    
    # 读取类别名称（可选）
    with open(meta_file, 'rb') as f:
        meta = pickle.load(f, encoding='bytes')
    class_names = [name.decode('utf-8') for name in meta[b'fine_label_names']]
    
    # 转换数据格式
    # CIFAR-100 数据格式: (N, 3072) 其中 3072 = 32*32*3
    # 需要归一化到 [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # 转换为 PyTorch Tensor
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train).long()
    X_test = torch.tensor(X_test)
    y_test = torch.tensor(y_test).long()
    
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print(f"图像维度: 3x32x32 (展平为 {X_train.shape[1]})")
    print(f"类别数: {len(class_names)}")
    print(f"类别示例: {class_names[:5]}")
    
    # 创建 DataLoader
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, test_loader, class_names


def show_cifar100_image(data, class_names=None):
    """
    显示 CIFAR-100 图像（用于验证）
    """
    import matplotlib.pyplot as plt
    
    # 数据是 (3072,) 格式: 前1024是R, 中间1024是G, 后1024是B
    r = data[:1024].reshape(32, 32)
    g = data[1024:2048].reshape(32, 32)
    b = data[2048:].reshape(32, 32)
    img = np.stack([r, g, b], axis=2)
    
    plt.imshow(img)
    plt.axis('off')
    if class_names:
        plt.title(class_names[0])
    plt.show()

