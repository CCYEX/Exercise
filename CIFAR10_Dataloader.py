import collections
import os
import random
import torch
import torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from d2l import torch as d2l

# --- 数据路径设置 ---
data_dir = './data'
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'test')

# --- 1. 读取标签和划分数据集 ---
def read_csv_labels(fname):
    """读取训练标签 CSV 文件"""
    with open(fname, 'r') as f:
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return tokens  # 返回格式: [['1', 'frog'], ['2', 'truck'], ...]

all_labels_raw = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))

# 创建标签映射 (字符串 -> 数字索引)
unique_labels = sorted(list(set(label for _, label in all_labels_raw)))
label_to_idx = {label: i for i, label in enumerate(unique_labels)}

# 手动划分验证集
valid_ratio = 0.1
random.seed(42)
random.shuffle(all_labels_raw)  # 随机打乱
split_idx = int(len(all_labels_raw) * (1 - valid_ratio))
train_samples = all_labels_raw[:split_idx]
valid_samples = all_labels_raw[split_idx:]
train_valid_samples = all_labels_raw  # 用于最终训练的全量数据


# --- 2. 自定义 Dataset 类 ---
class CIFAR10Dataset(Dataset):
    def __init__(self, samples, folder, transform, is_test=False):
        """
        samples: 如果是训练/验证集，则是 [[id, label_name], ...]；如果是测试集，则是文件名列表
        folder: 图片所在文件夹路径
        transform: 图像增广操作
        """
        self.samples = samples
        self.folder = folder
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.is_test:
            img_name = self.samples[idx]
            label = 0  # 测试集没有标签，返回伪标签
            img_path = os.path.join(self.folder, img_name)
        else:
            img_id, label_name = self.samples[idx]
            label = label_to_idx[label_name]
            img_path = os.path.join(self.folder, f"{img_id}.png")

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# --- 3. 图像增广 (保持原参数不变) ---
transform_train = torchvision.transforms.Compose([
    torchvision.transforms.Resize(40),
    torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0), ratio=(1.0, 1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

# --- 4. 读取数据集 (使用 DataLoader) ---
batch_size = 128

train_ds = CIFAR10Dataset(train_samples, train_dir, transform_train)
valid_ds = CIFAR10Dataset(valid_samples, train_dir, transform_test)
train_valid_ds = CIFAR10Dataset(train_valid_samples, train_dir, transform_train)

# 测试集直接读取目录下所有文件
test_files = sorted(os.listdir(test_dir))
test_ds = CIFAR10Dataset(test_files, test_dir, transform_test, is_test=True)

train_iter = DataLoader(train_ds, batch_size, shuffle=True, drop_last=True)
valid_iter = DataLoader(valid_ds, batch_size, shuffle=False, drop_last=False)
train_valid_iter = DataLoader(train_valid_ds, batch_size, shuffle=True, drop_last=True)
test_iter = DataLoader(test_ds, batch_size, shuffle=False, drop_last=False)


# --- 5. 模型 Resnet18 (保持不变) ---
def get_net():
    num_classes = 10
    net = d2l.resnet18(num_classes, 3)
    return net


loss = nn.CrossEntropyLoss(reduction="none")


def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period, lr_decay):
    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], legend=legend)
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])

    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches, (metric[0] / metric[2], metric[1] / metric[2], None))

        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
            animator.add(epoch + 1, (None, None, valid_acc))
        scheduler.step()

    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
                     f' examples/sec on {str(devices)}')


# --- 执行训练 ---
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 2e-4, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period, lr_decay)