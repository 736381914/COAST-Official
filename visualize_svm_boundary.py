import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import OneClassSVM, SVC


def draw_oneclass_svm_boundary():
    np.random.seed(42)

    # (1) 生成 ID 数据
    n_inliers = 180
    X_in = 0.13 * np.random.randn(n_inliers, 2)   # (180, 2)
    X_in += np.array([0.0, 0.0])  # (180, 2)

    # (2) 生成 Ours 离群值: 离中心更近一些, 环更紧
    n_outliers = 200
    # 随机生成角度: 0 到 2π 表示一整圈, 共生成 200 个角度
    angles = np.random.uniform(0, 2 * np.pi, n_outliers)  # (200,)
    # 随机生成半径: 最小半径 0.4, 最大半径 0.60, 共生成 200 个半径
    radii = np.random.uniform(0.4, 0.60, n_outliers)   # (200), dream:0.78 0.9
    # 把 角度 + 半径 转换成二维坐标 (x, y)
    # 极坐标转直角坐标公式:
    # x = r cos(θ)
    # y = r sin(θ)
    X_out = np.stack([
        radii * np.cos(angles),  # 得到所有点的 x 坐标
        radii * np.sin(angles)  # 得到所有点的 y 坐标
    ], axis=1)  # (200, 2)
    # 给这些环状点再加一点随机噪声
    X_out += 0.025 * np.random.randn(n_outliers, 2)  # (200, 2), dream: 0.045

    # (3) 合并两类数据 并 构造标签
    X = np.vstack([X_in, X_out])  # (380, 2)
    # 构造标签
    y = np.hstack([
        np.zeros(len(X_in)),  # (180,)
        np.ones(len(X_out))  # (200,)
    ])  # (380,)

    # (4) 创建二分类 SVM 模型: 用两类数据学分类边界
    # kernel="rbf", 表示使用 RBF 核函数, 也叫高斯核, 作用是让 SVM 学到非线性边界
    # gamma: 控制边界对局部细节有多敏感
    # gamma 大: 边界更贴数据、更容易弯曲
    # gamma 小: 边界更平滑、更大
    # C: 误分类惩罚系数。
    # C 大: 更努力把两类分开，边界更严格
    # C 小: 允许少量分错，边界更平滑
    clf = SVC(kernel="rbf", gamma=1.0, C=1.0)
    # 训练模型
    clf.fit(X, y)

    # (5) 构造网格并计算 decision function
    # 生成二维平面上的坐标网格
    xx, yy = np.meshgrid(
        np.linspace(-1, 1, 500),  # (500,)
        np.linspace(-1, 1, 500)  # (500,)
    )  # (500, 500), (500, 500)

    # xx.ravel(): 把 xx 从二维矩阵拉平成一维数组, (250000,)
    # yy.ravel(): 把 yy 从二维矩阵拉平成一维数组, (250000,)
    # np.c_[ ... ]: c_ 表示按列拼接
    grid = np.c_[xx.ravel(), yy.ravel()]  # (250000, 2)
    # 让 SVM 对这些点逐个计算 决策分数
    # 分数 大于 0: 更偏向某一类
    # 分数 小于 0: 更偏向另一类
    # 分数 等于 0: 就在决策边界上
    Z = clf.decision_function(grid)  # (250000,)
    Z = Z.reshape(xx.shape)  # (500, 500)

    # (6) 绘图
    fig, ax = plt.subplots(figsize=(3, 3), dpi=220)

    # 绘制等高线图
    ax.contourf(
        xx, yy, Z,  # 坐标网格 以及 每个位置的 SVM 决策分数
        levels=[Z.min(), 0, Z.max()],  # 把 Z 的数值范围分成两段: Z.min() ~ 0, 0 ~ Z.max()
        colors=["#8bbfad", "#e19588"],  # Z.min() ~ 0 用 #b9d6cf, 0 ~ Z.max() 用 #d9998b
        alpha=1.0
    )

    # 绘制等高线, 只画线, 不填充颜色
    # np.linspace(a, b, 8): 从 a 到 b 均匀取 8 个数
    ax.contour(
        xx, yy, Z,  # 坐标网格 以及 每个位置的 SVM 决策分数
        levels=np.linspace(Z.min() * 0.8, Z.max() * 0.8, 8),  # 从 Z.min() * 0.8 到 Z.max() * 0.8 均匀取 8 个数
        colors="#ffffff",
        linewidths=0.3,  # 线宽
        linestyles="--",
        alpha=0.8  # 透明度
    )

    # 绘制决策边界, 只画线, 不填充颜色
    ax.contour(
        xx, yy, Z,  # 坐标网格 以及 每个位置的 SVM 决策分数
        levels=[0],  # 只画 Z = 0 的等高线
        colors="#000000",
        linewidths=1,  # 线宽
        linestyles="-",
        zorder=5
    )

    # ID 数据 (180, 2)
    ax.scatter(
        X_in[:, 0], X_in[:, 1],
        s=12,
        c="#ffffff",
        edgecolors="none",
        linewidths=0.8,
        alpha=1.0,
        zorder=3
    )

    # OOD 数据 (200, 2)
    ax.scatter(
        X_out[:, 0], X_out[:, 1],
        s=12,
        c="#000000",
        edgecolors="none",
        linewidths=0.8,
        alpha=1.0,
        zorder=4
    )

    ax.set_xlim(-1, 1)  # 设置 x 轴的显示范围
    ax.set_ylim(-1, 1)  # 设置 y 轴的显示范围
    ax.set_aspect("equal")  # 让 x 轴和 y 轴的单位长度一样
    ax.set_xticks([])  # 把 x 轴刻度去掉
    ax.set_yticks([])  # 把 y 轴刻度去掉

    # spines 指的是上边框, 下边框, 左边框,右边框
    for spine in ax.spines.values():
        spine.set_visible(False)  # 把坐标图的四条边框线全部隐藏

    plt.savefig("./visualize/binary_svm_boundary_ours.png", dpi=300, bbox_inches="tight", pad_inches=0)


if __name__ == "__main__":
    draw_oneclass_svm_boundary()