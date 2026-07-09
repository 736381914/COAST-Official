import os
from torchvision import datasets
from PIL import Image

def save_cifar100(root):
    # 生成 train/ 和 test/ 目录
    train_root = os.path.join(root, "train")
    test_root = os.path.join(root, "test")
    os.makedirs(train_root, exist_ok=True)
    os.makedirs(test_root, exist_ok=True)

    # 获取类别名称（100类）
    tmp = datasets.CIFAR100(root=root, download=True)
    class_names = tmp.classes  # fine label names，如 "apple", "bee", ...

    # 创建 100 个类别文件夹
    for split_root in [train_root, test_root]:
        for cls in class_names:
            os.makedirs(os.path.join(split_root, cls), exist_ok=True)

    # 加载训练集 & 测试集
    train_set = datasets.CIFAR100(root, train=True, download=True)
    test_set = datasets.CIFAR100(root, train=False, download=True)

    print("Saving training set...")
    save_split(train_set, train_root, class_names)

    print("Saving test set...")
    save_split(test_set, test_root, class_names)

    print("Done!")


def save_split(dataset, split_root, class_names):
    # 每个类别的编号计数器（从 1 开始）
    counters = {cls: 1 for cls in class_names}

    for img, label in dataset:
        cls_name = class_names[label]
        idx = counters[cls_name]

        # 输出路径
        filename = f"{cls_name}_{idx}.jpeg"
        save_path = os.path.join(split_root, cls_name, filename)

        # 保存图片为 JPEG
        img.save(save_path, format="JPEG")

        # 编号 +1
        counters[cls_name] += 1


if __name__ == "__main__":
    root = "/home/zrf/datasets/CIFAR100"   # 目标目录
    save_cifar100(root)
