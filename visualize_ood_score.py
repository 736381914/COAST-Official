from matplotlib import rcParams, font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
import seaborn as sns
import pickle
import matplotlib as mpl


def visualize_With_Without_OOD_Score():

    # 设置 Times New Roman 字体
    font_path = ['/home/zrf/Fonts/times.ttf', '/home/zrf/Fonts/timesbd.ttf']
    for path in font_path:
        fm.fontManager.addfont(path)
    times_new_roman = fm.FontProperties(fname=font_path[0]).get_name()
    # 全局设置默认字体
    rcParams['font.family'] = times_new_roman

    # 避免使用 Type 3 字体
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    # ============ 读取 no reg dict =============
    with open('./visualize_pkl/ood_score_c100_no_reg.pkl', 'rb') as f:
        ood_score_dict_no_reg = pickle.load(f)

    # ID 的 OOD 分数以及 fpr95
    ood_score_ID_no_reg = ood_score_dict_no_reg['ID']['ood_score']
    fpr_ID_no_reg = ood_score_dict_no_reg['ID']['fpr']

    # Textures 的 OOD 分数以及 fpr95
    ood_score_textures_no_reg = ood_score_dict_no_reg['Textures']['ood_score']
    fpr_textures_no_reg = ood_score_dict_no_reg['Textures']['fpr']

    # SVHN 的 OOD 分数以及 fpr95
    ood_score_svhn_no_reg = ood_score_dict_no_reg['SVHN']['ood_score']
    fpr_svhn_no_reg = ood_score_dict_no_reg['SVHN']['fpr']

    # Places365 的 OOD 分数以及 fpr95
    ood_score_places365_no_reg = ood_score_dict_no_reg['Places365']['ood_score']
    fpr_places365_no_reg = ood_score_dict_no_reg['Places365']['fpr']

    # LSUN-C 的 OOD 分数以及 fpr95
    ood_score_lsunc_no_reg = ood_score_dict_no_reg['LSUN_C']['ood_score']
    fpr_lsunc_no_reg = ood_score_dict_no_reg['LSUN_C']['fpr']

    # LSUN-R 的 OOD 分数以及 fpr95
    ood_score_lsunr_no_reg = ood_score_dict_no_reg['LSUN_R']['ood_score']
    fpr_lsunr_no_reg = ood_score_dict_no_reg['LSUN_R']['fpr']

    # iSUN 的 OOD 分数以及 fpr95
    ood_score_isun_no_reg = ood_score_dict_no_reg['iSUN']['ood_score']
    fpr_isun_no_reg = ood_score_dict_no_reg['iSUN']['fpr']

    # ============ 读取 reg dict =============
    with open('./visualize_pkl/ood_score_c100_reg.pkl', 'rb') as f:
        ood_score_dict_reg = pickle.load(f)

    # ID 的 OOD 分数以及 fpr95
    ood_score_ID_reg = ood_score_dict_reg['ID']['ood_score']
    fpr_ID_reg = ood_score_dict_reg['ID']['fpr']

    # Textures 的 OOD 分数以及 fpr95
    ood_score_textures_reg = ood_score_dict_reg['Textures']['ood_score']
    fpr_textures_reg = ood_score_dict_reg['Textures']['fpr']

    # SVHN 的 OOD 分数以及 fpr95
    ood_score_svhn_reg = ood_score_dict_reg['SVHN']['ood_score']
    fpr_svhn_reg = ood_score_dict_reg['SVHN']['fpr']

    # Places365 的 OOD 分数以及 fpr95
    ood_score_places365_reg = ood_score_dict_reg['Places365']['ood_score']
    fpr_places365_reg = ood_score_dict_reg['Places365']['fpr']

    # LSUN-C 的 OOD 分数以及 fpr95
    ood_score_lsunc_reg = ood_score_dict_reg['LSUN_C']['ood_score']
    fpr_lsunc_reg = ood_score_dict_reg['LSUN_C']['fpr']

    # LSUN-R 的 OOD 分数以及 fpr95
    ood_score_lsunr_reg = ood_score_dict_reg['LSUN_R']['ood_score']
    fpr_lsunr_reg = ood_score_dict_reg['LSUN_R']['fpr']

    # iSUN 的 OOD 分数以及 fpr95
    ood_score_isun_reg = ood_score_dict_reg['iSUN']['ood_score']
    fpr_isun_reg = ood_score_dict_reg['iSUN']['fpr']

    # 构造数据
    ID = [ood_score_ID_no_reg, ood_score_ID_reg]
    OOD_dataset_1 = [ood_score_textures_no_reg, ood_score_textures_reg]
    OOD_dataset_2 = [ood_score_lsunc_no_reg, ood_score_lsunc_reg]

    FPR_OOD_dataset_2 = [17.97, 2.52]
    FPR_OOD_dataset_2_label = [fpr_lsunc_no_reg * 100, fpr_lsunc_reg * 100]
    FPR_OOD_dataset_1 = [21.82, 7.73]
    FPR_OOD_dataset_1_label = [fpr_textures_no_reg * 100, fpr_textures_reg * 100]

    colors = {
        "ID": "#ebc573",
        "OOD_dataset_1": "#d16d79",
        "OOD_dataset_2": "#565b91"
    }

    # 创建整体画布, 不启用 自动布局 的机制
    fig = plt.figure(figsize=(6, 3), constrained_layout=False)
    # 创建 1 行 2 列的图结构, 左图占比 3，右图占比 1, 两图之间空隙为 0
    gs = GridSpec(1, 2, width_ratios=[3, 1], wspace=0)

    # 左侧大 ax (包含两个子图)
    ax_density = fig.add_subplot(gs[0, 0])
    ax_density.set_xticks([])  # 去掉 x 轴刻度 和 刻度标签
    ax_density.set_yticks([])  # 去掉 y 轴刻度 和 刻度标签
    ax_density.set_xlabel("OOD Score", labelpad=4, fontsize=11)  # 添加 x label
    ax_density.set_ylabel("Density", labelpad=-6, fontsize=11)  # 添加 y label
    ax_density.set_frame_on(False)  # 去掉边框
    ax_density.text(0.40, 0.78, "# Training Without Virtual Outliers", va='center', color='#808080', fontsize=8)
    ax_density.text(0.42, 0.30, "# Training With Virtual Outliers", va='center', color='#808080', fontsize=8)

    # 创建两个小密度图 ax, 放在左侧大 ax 里
    pos1 = [0.13, 0.53, 0.52, 0.33]  # [x, y, w, h] for epoch 1
    pos2 = [0.13, 0.18, 0.52, 0.33]  # epoch 2
    sub_axs = [fig.add_axes(pos1), fig.add_axes(pos2)]

    for i, ax in enumerate(sub_axs):
        sns.kdeplot(ID[i], ax=ax, color=colors["ID"], fill=True, linewidth=1, alpha=0.85, bw_adjust=0.05,
                    label="ID (CIFAR-100)" if i == 0 else "", zorder=3)
        sns.kdeplot(OOD_dataset_1[i], ax=ax, color=colors["OOD_dataset_1"], fill=True, linewidth=1, alpha=0.85, bw_adjust=0.05,
                    label="OOD (Textures)" if i == 0 else "", zorder=2)
        sns.kdeplot(OOD_dataset_2[i], ax=ax, color=colors["OOD_dataset_2"], fill=True, linewidth=1, alpha=0.85, bw_adjust=0.05,
                    label="OOD (LSUN-C)" if i == 0 else "", zorder=1)

        # 上面 + 下面
        ax.set_yticks([])  # 去掉 y 轴刻度 和 刻度标签
        ax.set_ylabel("")  # 去掉 y label
        ax.tick_params(axis='x', labelsize=9)  # 设置刻度字体大小
        ax.set_frame_on(False)  # 去掉边框

        if i == 0:  # 上面
            # 添加图例
            # loc="upper center" 将图例放置在图像的顶部中心。
            # bbox_to_anchor=(0.5, 1.053) 以图表的中心 (0.5) 为基准，向上移动到 1.15 的位置。
            # ncol=3 将图例分成 3列，方便在图表顶部横向排列。
            # columnspacing=5 多列图例之间的间距为 5
            # frameon=False 不显示边框
            ax.legend(loc="upper center", bbox_to_anchor=(0.78, 1.4), ncol=3, columnspacing=3, frameon=False)
            # 将 x 轴的主刻度设置为最多 6 个, MaxNLocator 会根据数据的范围, 自动选择合适的刻度位置
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        else:  # 下面
            # 将 x 轴的主刻度设置为最多 6 个, MaxNLocator 会根据数据的范围, 自动选择合适的刻度位置
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.set_xlim(-5, 18)  # 设置 x 轴的显示范围


    # 右侧大 ax (绘制 FPR 条形图)
    ax_fpr = fig.add_subplot(gs[0, 1])
    bar_height = 0.07  # 稍微瘦一些
    centers = [0.8, 0.33]

    # 画两个 epoch 的条形图
    for i in range(2):  # 0 - 1
        base = centers[i]  # 控制条形垂直位置
        ax_fpr.barh(base, FPR_OOD_dataset_2[i], color=colors["OOD_dataset_2"], height=bar_height,
                    label="LSUN-C" if i == 0 else "")
        ax_fpr.barh(base - bar_height - 0.008, FPR_OOD_dataset_1[i], color=colors["OOD_dataset_1"], height=bar_height,
                    label="Textures" if i == 0 else "")
        ax_fpr.text(FPR_OOD_dataset_2[i] + 0.4, base, f"{FPR_OOD_dataset_2_label[i]:.2f}", va='center',
                    fontsize=10)
        ax_fpr.text(FPR_OOD_dataset_1[i] + 0.4, base - bar_height - 0.008, f"{FPR_OOD_dataset_1_label[i]:.2f}", va='center',
                    fontsize=10)

    # 在 0.33 处绘制 without 的透明条形图
    base = centers[1]  # 控制条形垂直位置
    ax_fpr.barh(base, FPR_OOD_dataset_2[0], color=colors["OOD_dataset_2"], height=bar_height, alpha=0.10)
    ax_fpr.barh(base - bar_height - 0.008, FPR_OOD_dataset_1[0], color=colors["OOD_dataset_1"], height=bar_height, alpha=0.10)
    ax_fpr.text(FPR_OOD_dataset_2[0] + 0.4, base, f"↓{FPR_OOD_dataset_2_label[0] - FPR_OOD_dataset_2_label[1]:.2f}",
                va='center', color='red', fontsize=10)
    ax_fpr.text(FPR_OOD_dataset_1[0] + 0.4, base - bar_height - 0.008, f"↓{FPR_OOD_dataset_1_label[0] - FPR_OOD_dataset_1_label[1]:.2f}",
                va='center', color='red', fontsize=10)

    ax_fpr.set_xlim(0, max(max(FPR_OOD_dataset_2), max(FPR_OOD_dataset_1)) + 5)  # 设置 x 轴的显示范围
    ax_fpr.set_xticks([])  # 去掉 x 轴刻度线和刻度值
    ax_fpr.set_ylim(0, 1)  # 设置 y 轴的显示范围
    ax_fpr.set_yticks([(centers[0] + (centers[0] - bar_height - 0.008)) / 2, (centers[1] + (centers[1] - bar_height - 0.008)) / 2])  # 设置 y 轴刻度的位置
    ax_fpr.set_yticklabels(['w/o outlier', 'w/ outlier'], rotation=90, ha='center', va='center')
    ax_fpr.tick_params(axis='y', pad=6, labelsize=10)  # 设置刻度字体大小
    ax_fpr.set_xlabel("FPR95 (%) ↓", fontsize=11, labelpad=4)  # 设置 x 轴标签
    ax_fpr.set_ylabel("Setting", fontsize=11, labelpad=4)  # 设置 y 轴标签

    # 移除四条边框线
    ax_fpr.spines['top'].set_visible(False)
    ax_fpr.spines['right'].set_visible(False)
    ax_fpr.spines['bottom'].set_visible(False)
    ax_fpr.spines['left'].set_visible(True)  # 保留左边框 (y轴)
    ax_fpr.spines['left'].set_linewidth(0.6)  # 设置左边框线宽度

    # 保存图片
    plt.savefig('./visualize/ood_score_reg_no_reg.png', dpi=500, bbox_inches='tight')

    # 保存 PDF
    plt.savefig('./visualize/ood_score_reg_no_reg.pdf', bbox_inches='tight')


if __name__ == '__main__':
    visualize_With_Without_OOD_Score()