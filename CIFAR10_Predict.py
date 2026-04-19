import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision
from d2l import torch as d2l

# --- 1. 配置路径和参数 ---
data_dir = './data'
test_dir = os.path.join(data_dir, 'test')
labels_file = os.path.join(data_dir, 'trainLabels.csv')
model_path = 'cifar10_resnet18.params'  # 你之前保存的参数文件名
batch_size = 128
device = d2l.try_gpu()


# --- 2. 获取标签映射 (必须与训练时完全一致) ---
def get_label_mapping(fname):
    with open(fname, 'r') as f:
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    # 这里的排序顺序决定了索引 0-9 对应哪个单词，必须与训练代码一致
    unique_labels = sorted(list(set(label for _, label in tokens)))
    return unique_labels


idx_to_label = get_label_mapping(labels_file)


# --- 3. 定义数据集类 (与训练时一致) ---
class CIFAR10TestDataset(Dataset):
    def __init__(self, folder, transform):
        self.folder = folder
        self.transform = transform
        # 必须排序，确保输出顺序和 id 对应
        self.filenames = sorted(os.listdir(folder))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_name = self.filenames[idx]
        img_path = os.path.join(self.folder, img_name)
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        # 返回图像和文件名（方便最后提取 ID）
        return img, img_name


# --- 4. 图像增广 (使用测试集的增广方式) ---
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])


# --- 5. 加载模型 ---
def get_net():
    num_classes = 10
    # 注意：d2l.resnet18 如果是自己定义的结构，请确保代码一致
    net = d2l.resnet18(num_classes, 3)
    return net


def predict():
    # 准备数据
    test_ds = CIFAR10TestDataset(test_dir, transform_test)
    test_iter = DataLoader(test_ds, batch_size, shuffle=False)

    # 初始化模型并加载参数
    net = get_net()
    # 加载保存的 state_dict
    net.load_state_dict(torch.load(model_path, map_location=device))
    net = net.to(device)
    net.eval()  # 切换到预测模式

    all_preds = []
    all_ids = []

    print(f"正在设备 {device} 上进行预测...")
    with torch.no_grad():
        for X, filenames in test_iter:
            X = X.to(device)
            outputs = net(X)
            preds = outputs.argmax(dim=1).cpu().numpy()

            # 保存预测结果
            for pred, fname in zip(preds, filenames):
                all_preds.append(idx_to_label[pred])
                # 提取数字 ID (例如 '123.png' -> '123')
                all_ids.append(os.path.splitext(fname)[0])

    # --- 6. 生成提交文件 ---
    df = pd.DataFrame({
        'id': all_ids,
        'label': all_preds
    })

    # 转换为整数排序，确保 1, 2, 3... 的顺序
    df['id'] = df['id'].astype(int)
    df = df.sort_values('id')

    output_file = 'submission.csv'
    df.to_csv(output_file, index=False)
    print(f"预测完成！结果已保存至 {output_file}")


if __name__ == '__main__':
    predict()