from sampler import IdentitySampler, RandomSampler, GreedyCoresetSampler, ApproximateGreedyCoresetSampler
from matplotlib import rcParams, font_manager as fm
import matplotlib.pyplot as plt
import torch
import numpy as np


def sample_fill_square(N=5000, seed=0, jitter=2.0):
    """
    生成 N 个 2D 点，尽量均匀铺满 [0,1]x[0,1]
    jitter: 抖动强度（0~1），越大越随机
    """
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(N)))
    xs = np.linspace(0, 1, side, endpoint=True)
    ys = np.linspace(0, 1, side, endpoint=True)
    grid = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T  # (side^2, 2)

    # 网格间距
    step = 1.0 / (side - 1) if side > 1 else 1.0
    noise = (rng.random(grid.shape) - 0.5) * step * jitter
    pts = np.clip(grid + noise, 0, 1)

    return pts[:N]


def sample_separated_clusters(
    N=5000,
    seed=0,
    K=35,                 # 簇的个数
    cluster_std=0.025,    # 每个小簇的 "紧凑程度" (越小越紧)
    min_center_dist=0.15, # 簇中心最小间距 (越大越分离)
    max_tries=200000,     # 找中心的最大尝试次数
):
    """
    生成 N 个 2D 点，形成多个彼此分离的小簇，范围在 [0,1]x[0,1]
    """
    rng = np.random.default_rng(seed)

    # (1) 采样 K 个彼此 "足够远" 的簇中心 (拒绝采样)
    centers = []
    tries = 0
    while len(centers) < K and tries < max_tries:
        c = rng.random(2)  # uniform in [0,1]^2
        if not centers:
            centers.append(c)
        else:
            d2 = np.sum((np.asarray(centers) - c) ** 2, axis=1)  # 计算新点 c 到每一个已有中心的“欧氏距离平方”
            if np.all(d2 >= (min_center_dist ** 2)):  # 如果新中心 c 到所有已有中心的距离都 ≥ min_center_dist
                centers.append(c)
        tries += 1

    if len(centers) < K:
        # 如果 min_center_dist 太大导致放不下 K 个中心，就给个提示并继续用实际数量
        K = len(centers)

    centers = np.asarray(centers)  # (35, 2)

    # (2) 给每个簇分配点数 (用 Dirichlet 让大小有随机性, 更像真实簇)
    # Dirichlet 分布会生成一个长度为 K 的概率向量 weights, 可以理解为: K 个簇各自“占比”是多少
    weights = rng.dirichlet(np.ones(K))  # (35), array([0.03889793, 0.01941148, ... , 0.0157078 ])
    # Multinomial (多项分布) 会根据 weights 这个概率向量, 把 N 个点分配到 K 个簇里, 输出每个簇分到多少个点
    counts = rng.multinomial(N, weights)  # (35), array([35, 32, 15])

    # (3) 在每个中心附近采样高斯点, 并裁剪到 [0,1]
    pts = []
    for i in range(K):  # range(0, 35)
        n_i = counts[i]  # np.int64(35)
        if n_i == 0:
            continue
        # 围绕第 i 个簇中心生成 n_i 个二维点
        p = centers[i] + rng.normal(0.0, cluster_std, size=(n_i, 2))  # (35, 2)
        p = np.clip(p, 0.0, 1.0)  # (35, 2)
        pts.append(p)  # len == 34

    pts = np.vstack(pts) if pts else np.empty((0, 2), dtype=np.float32)  # (1000, 2)

    # 万一裁剪/空簇导致数量不够，补齐
    if pts.shape[0] < N:  # False
        need = N - pts.shape[0]
        extra_centers = centers[rng.integers(0, K, size=need)]
        extra = extra_centers + rng.normal(0.0, cluster_std, size=(need, 2))
        extra = np.clip(extra, 0.0, 1.0)
        pts = np.vstack([pts, extra])

    # pts: (1000, 2), N: 1000, pts[:N]: (1000, 2)
    return pts[:N]  # (1000, 2)


def tsne_visualization(data, sampled_data, percentage, name):

    # data: (N, D), can be numpy array or torch tensor
    if "torch" in str(type(data)):
        data = data.detach().cpu().numpy()
        sampled_data = sampled_data.detach().cpu().numpy()
    else:
        data = np.asarray(data)
        sampled_data = np.asarray(sampled_data)

    # 设置 Times New Roman 字体
    font_path = ['/home/zrf/Fonts/times.ttf', '/home/zrf/Fonts/timesbd.ttf']
    for path in font_path:
        fm.fontManager.addfont(path)
    times_new_roman = fm.FontProperties(fname=font_path[0]).get_name()
    # 全局设置默认字体
    rcParams['font.family'] = times_new_roman

    # 设置画布的大小
    fig, ax = plt.subplots(figsize=(2, 2), dpi=300)
    # 绘制散点
    ax.scatter(data[:, 0], data[:, 1], s=1, c='#6AA6CC', marker='d', linewidths=0.9)
    ax.scatter(sampled_data[:, 0], sampled_data[:, 1], s=2.5, c='#d52c2d')

    ax.set_title(f"Coverage: {percentage:.1%}", fontsize='large', pad=6)  # 设置标题
    ax.set_xlim(-0.05, 1.05)  # 设置 x 轴显示范围
    ax.set_ylim(-0.05, 1.05)  # 设置 y 轴显示范围
    ax.set_xticks([])  # 不显示任何 x 轴刻度和刻度标签
    ax.set_yticks([])  # 不显示任何 y 轴刻度和刻度标签
    if name == 'random_sampler':
        ax.set_ylabel('Random', fontsize='large', labelpad=4)  # 设置 y 轴标题
    else:
        ax.set_ylabel('Greedy Coreset', fontsize='large', labelpad=4)  # 设置 y 轴标题
    ax.set_aspect("equal", adjustable="box")  # 让 x 方向单位长度 = y 方向单位长度, 避免图被拉伸
    plt.savefig(f"./visualize/tsne_grid_{name}_{percentage}.png", dpi=300, bbox_inches="tight")  # 保存图片


# 采样网格数据
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
np.random.seed(0)  # 固定随机种子
data = sample_fill_square(2500)  # 生成 100 * 100 的网格数据
# data = sample_separated_clusters(1000)  # 生成多个分散的数据簇
print('原始数据: ', data.shape)

# RandomSampler: 随机选择特征, 采样过程简单且计算量较小, 但没有多样性保证
percentage=0.1
random_sampler = RandomSampler(percentage=percentage)  # 选择 10% 的样本
sampled_data = random_sampler.run(data)  # torch.Size([10, 768])
print('随机采样: ', sampled_data.shape)
tsne_visualization(data, sampled_data, percentage, 'random_sampler')

# GreedyCoresetSampler: 通过贪心算法选择具有最大多样性的核心集样本
percentage=0.1
greedy_sampler = GreedyCoresetSampler(percentage=percentage, device=device, dimension_to_project_features_to=2)  # 选择 10% 的样本
sampled_data = greedy_sampler.run(data)  # torch.Size([10, 768])
print('贪婪采样: ', sampled_data.shape)
tsne_visualization(data, sampled_data, percentage, 'greedy_sampler')

# ApproximateGreedyCoresetSampler: 与 GreedyCoresetSampler 类似, 但是采用近似方法, 减少计算量, 适用于大规模数据集
percentage=0.1
approx_sampler = ApproximateGreedyCoresetSampler(
    percentage=percentage,  # 选择 10% 的样本
    device=device,
    number_of_starting_points=10,  # 选择 10 个起始点
    dimension_to_project_features_to=2
)
sampled_data = approx_sampler.run(data)
print('近似贪婪采样: ', sampled_data.shape)
tsne_visualization(data, sampled_data, percentage, 'approx_sampler')