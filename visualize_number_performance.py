from matplotlib import rcParams, font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


# 绘制 OOD Number - Performance 折线图
def visualize_OOD_Number_Performance():

    # 设置 FPR95 数据
    OOD_number = ['10', '20', '50', '100', '200', '500', '1,000']
    FPR95_ours = np.array([42.80, 38.40, 32.99, 27.32, 26.40, 23.15, 17.58])
    FPR95_dream = np.array([50.36, 46.26, 40.86, 40.37, 39.89, 39.25, 38.76])

    # 设置 Times New Roman 字体
    font_path = ['/home/zrf/Fonts/comic.ttf', '/home/zrf/Fonts/comicbd.ttf']
    for path in font_path:
        fm.fontManager.addfont(path)
    times_new_roman = fm.FontProperties(fname=font_path[0]).get_name()
    # 全局设置默认字体
    rcParams['font.family'] = times_new_roman

    x = np.arange(len(OOD_number))

    fig, ax = plt.subplots(figsize=(4.5, 4))

    # 老配色
    # ax.plot(x, FPR95_C10, 'o--', label='FPR95 on CIFAR-10', color='#1f77b4')
    # ax.plot(x, FPR95_C100, 's--', label='FPR95 on CIFAR-100', color='#ff7f0e')
    # ax.plot(x, FPR95_In100, 'd--', label='FPR95 on ImageNet-100', color='#2ca02c')

    # 新配色
    ax.plot(x, FPR95_dream, 's--', label='DreamOOD', color='#ff7f0e', zorder=3)
    ax.plot(x, FPR95_ours, 'd--', label='Ours', color='#2ca02c', zorder=3)
    ax.fill_between(x, FPR95_ours, FPR95_dream, color='#feefbc', alpha=0.6,
                    linewidth=0)  # alpha 控制透明度

    # 红色点线
    plt.axhline(y=38.56, color='red', linestyle=':', linewidth=1.5, zorder=2)
    plt.text(0.06, 36.5, '38.76', color='red')

    # 设置 x 轴刻度和标签
    ax.set_xticks(x)
    ax.set_xticklabels(OOD_number)

    ax.set_xlabel('Number of OOD samples per class', fontsize=12)  # 设置 x 轴标签
    ax.set_ylabel('FPR95 (%)', fontsize=12)  # 设置 y 轴标签

    ax.spines['top'].set_visible(False)  # 去除顶部边框线
    ax.spines['right'].set_visible(False)  # 去除右边框线

    plt.grid(True, linestyle='--', alpha=0.5)  # 显示网格
    plt.legend()
    plt.tight_layout()

    # 加粗最后一个标签
    # for i, label in enumerate(ax.get_xticklabels()):
    #     if i == 3 or i == len(OOD_number) - 1:  # 最后一个
    #         label.set_fontweight('bold')  # 加粗
    #         label.set_color('black')  # 可选：设置颜色更突出

    # 设置左下角双横线"断轴"标记
    # 在 axes 坐标系下画两条双横线
    d = 0.005
    # transform=ax.transAxes 坐标是 axes 相对坐标, (0, 0) 表示坐标轴左下角, (1, 1) 表示坐标轴右上角
    # color='black' 线的颜色是黑色
    # clip_on=False 线画到了坐标轴区域外面, 也不要裁掉
    # linewidth=1.6 线宽是 1.6
    kwargs = dict(transform=ax.transAxes, color='black', clip_on=False, linewidth=1.2)
    ax.plot((-d, +d), (0.04, 0.05), **kwargs, zorder=4)
    ax.plot((-d, +d), (0.06, 0.07), **kwargs, zorder=4)

    # 将断轴中间那段 y 轴盖掉
    ax.plot(
        [0, 0], [0.045, 0.065],
        transform=ax.transAxes,
        color='#FFFFFF',  # 要和背景颜色一致
        linewidth=3,
        clip_on=False,
        zorder=3
    )

    # 保存图片
    plt.savefig('./visualize/ood_number_performance.png', dpi=500)


if __name__ == '__main__':
    visualize_OOD_Number_Performance()