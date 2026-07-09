from matplotlib import rcParams, font_manager as fm
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
import numpy as np
import pickle


def TSNE_Visualize_OOD_Cover(f, ID_cover, OOD_cover):  # (6920, 512) = 5000 + 960 + 960

    # 使用TSNE进行降维处理。降至2维。
    tsne = TSNE(n_components=2, init='pca', random_state=0)
    data = tsne.fit_transform(f)  # (6920, 2)

    # 设置 Times New Roman 字体
    font_path = ['/home/zrf/Fonts/times.ttf', '/home/zrf/Fonts/timesbd.ttf']
    for path in font_path:
        fm.fontManager.addfont(path)
    times_new_roman = fm.FontProperties(fname=font_path[0]).get_name()
    # 全局设置默认字体
    rcParams['font.family'] = times_new_roman

    # 将结果拆分
    ID = data[:5000]
    OOD_dataset = data[5000:5960]
    Outliers = data[5960:]

    # 设置画布的大小
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    # 绘制 ID 特征
    ax.scatter(ID[:, 0], ID[:, 1], c='#ebc573', label='ID (ImageNet-100)', alpha=0.8, s=8)
    # 绘制 Textures 特征
    ax.scatter(OOD_dataset[:, 0], OOD_dataset[:, 1], c='#d16d79', label='OOD (Textures)', alpha=0.8, s=8)
    # 绘制 Outlier 特征
    ax.scatter(Outliers[:, 0], Outliers[:, 1], c='#565b91', label=f'OOD (Ours)', alpha=0.8, s=8)

    # 添加文本
    plt.text(0.5, 1.01, f'ID Coverage: {ID_cover:.2f} %; OOD Coverage: {OOD_cover:.2f} %', ha='center', va='bottom',
             transform=plt.gca().transAxes, fontsize=14)  # 将坐标归一化到 [0, 1]

    plt.legend(loc='lower right', fontsize='large')

    plt.tight_layout()

    # 保存图片
    plt.savefig(f'./visualize/ood_cover_in100.png', dpi=300)


if __name__ == '__main__':
    # 从文件加载 feat_dict
    with open('./visualize_pkl/ood_cover_in100.pkl', 'rb') as f:
        feat_dict = pickle.load(f)

    # 取出 ID 特征
    feat_ID = feat_dict['ID']  # (5000, 512)

    # 取出 iNaturalist 特征
    feat_inat = feat_dict['inat']  # (960, 512)

    # 取出 Places 特征
    feat_place = feat_dict['place']  # (960, 512)

    # 取出 SUN 特征
    feat_sun = feat_dict['sun']  # (960, 512)

    # 取出 Textures 特征
    feat_text = feat_dict['text']  # (960, 512)

    # 取出 Outlier 特征
    feat_outlier = feat_dict['outlier']  # (960, 512)

    # 计算特征覆盖率
    # epsilon: 距离阈值
    def compute_coverage(A, B, epsilon=6):
        dists = pairwise_distances(B, A)  # 计算 B 到 A 所有点的距离
        min_dists = np.min(dists, axis=1)  # B 中每个点到 A 的最近距离
        covered = np.sum(min_dists < epsilon)  # 被覆盖的点数
        return covered / len(B) * 100  # 覆盖率

    # 计算 iNaturalist 被 feat_outlier 的覆盖率
    cover_OOD_Ours = compute_coverage(feat_outlier, feat_text)
    # 计算 ID 被 feat_outlier 的覆盖率
    cover_ID_Ours = compute_coverage(feat_outlier, feat_ID)
    print("cover_OOD_Ours: ", cover_OOD_Ours)
    print("cover_ID_Ours: ", cover_ID_Ours)

    # ID + iNaturalist + Outlier
    f = np.concatenate((feat_ID, feat_text, feat_outlier), axis=0)  # (6920, 512) = 5000 + 960 + 960
    TSNE_Visualize_OOD_Cover(f, ID_cover=cover_ID_Ours, OOD_cover=cover_OOD_Ours)

