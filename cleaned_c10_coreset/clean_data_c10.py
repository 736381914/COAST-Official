from pathlib import Path
import torch, sys, os
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 把"上级目录"加入模块搜索路径
from sampler_idx import ApproximateGreedyCoresetSampler

root = Path("/home/zrf/datasets/CIFAR10/train")
device = "cuda" if torch.cuda.is_available() else "cpu"
save_dir = './'

w = ResNet50_Weights.IMAGENET1K_V2
transform = w.transforms()
model = resnet50(weights=w).to(device)
model.fc = torch.nn.Identity()
model.eval()

exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
batch_size = 64

# p: /home/zrf/datasets/CIFAR10/train/frog
# p.is_dir(): True
# p.name: frog
# cate_list: ['airplane', 'automobile', ... , 'truck']
cate_list = sorted([p.name for p in root.iterdir() if p.is_dir()])  # len = 10

per_class = {}  # {cate: {"names": [...], "feats": Tensor[Nc,2048]}}

with torch.inference_mode():  # 不构建计算图, 更省资源, 适合固定模型推理
    for cate in cate_list:  # 'airplane'
        cate_dir = root / cate  # '/home/zrf/datasets/CIFAR10/train/airplane'
        # p: /home/zrf/datasets/CIFAR10/train/airplane/airplane_297.jpeg
        # p.is_file(): True
        # p.suffix.lower(): .jpeg
        # paths: ['.../train/airplane/airplane_1.jpeg', ... , '.../train/airplane/airplane_999.jpeg']
        paths = sorted([p for p in cate_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])  # len = 5000
        # p: '/home/zrf/datasets/CIFAR10/train/airplane/airplane_1.jpeg'
        # p.name: 'airplane_1.jpeg'
        # names: ['airplane_1.jpeg', 'airplane_10.jpeg', ... , 'airplane_999.jpeg']
        names = [p.name for p in paths]  # len = 5000

        feats_chunks = []
        for i in range(0, len(paths), batch_size):  # range(0, 5000, 64)
            # paths[0:64]: ['.../train/airplane/airplane_1.jpeg', ... , '.../train/airplane/airplane_1055.jpeg']
            # p: PosixPath('/home/zrf/datasets/CIFAR10/train/airplane/airplane_1.jpeg')
            # imgs: [torch.Size([3, 224, 224]), torch.Size([3, 224, 224]), ... , torch.Size([3, 224, 224])]
            imgs = [transform(Image.open(p).convert("RGB")) for p in paths[i:i+batch_size]]  # len = 64
            x = torch.stack(imgs).to(device)  # 新增一维来叠起来, torch.Size([64, 3, 224, 224])
            # model(x): torch.Size([64, 2048])
            feats_chunks.append(model(x).cpu())  # [torch.Size([64, 2048]), ... , torch.Size([8, 2048])], len = 79

        feats = torch.cat(feats_chunks, dim=0) if feats_chunks else torch.empty((0, 2048))  # torch.Size([5000, 2048])
        # cate: 'airplane'
        # names: len = 5000
        # feats: torch.Size([5000, 2048])
        per_class[cate] = {"names": names, "feats": feats}

        print(cate, len(names), feats.shape)

        # 近似贪婪核心集采样
        approx_sampler = ApproximateGreedyCoresetSampler(
            percentage=0.2,  # 选择 20% 的样本
            device=device,
            number_of_starting_points=500,  # 选择 10 个起始点
            dimension_to_project_features_to=256
        )
        _, sample_indices = approx_sampler.run(feats)
        print('近似贪婪采样: ', _.shape, sample_indices.shape)

        # ['airplane_4345.jpeg', 'airplane_533.jpeg', ... , 'airplane_383.jpeg']
        sampled_names = [names[i] for i in sample_indices]  # len = 1000
        sampled_feats = feats[sample_indices]  # torch.Size([1000, 2048])

        os.makedirs(save_dir, exist_ok=True)  # ./
        # ('./', 'airplane.txt') -> ./airplane.txt
        with open(os.path.join(save_dir, f'{cate}.txt'), 'w') as f:
            for item in sampled_names:  # airplane_4345.jpeg
                f.write("%s\n" % item)

