import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import rcParams, font_manager as fm
from matplotlib.patches import Patch
import matplotlib as mpl

def visualize_sampler_rate():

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

    # 设置数据
    models = [
        r'2.0%',
        r'5.0%',
        r'8.0%',
        r'10.0%',
        r'15.0%',
        r'20.0%',
        r'30.0%'
    ]

    random = [44.51, 37.10, 33.88, 34.11, 29.10, 27.10, 26.28]
    coreset = [38.36, 31.17, 28.93, 27.32, 26.73, 26.35, 26.13]

    # 优选颜色组合顺序
    # group_colors = [
    #     '#1f77b4',  # blue
    #     '#ff7f0e',  # orange
    #     '#2ca02c',  # green
    #     '#9467bd',  # purple
    #     '#d62728',  # red
    #     '#8c564b',  # brown
    #     '#e377c2',  # pink
    # ]

    # 次选颜色组合顺序
    group_colors = [
        '#1f77b4',  # blue
        '#2ca02c',  # green
        '#ff7f0e',  # orange
        '#d62728',  # red
        '#9467bd',  # purple
        '#8c564b',  # brown
        '#e377c2',  # pink
    ]

    # 工具函数: 生成浅色
    def lighten_color(color, factor=0.55):
        # mcolors.to_rgb(): 将十六进制颜色 color 转成 rgb 三元组
        # np.array(): 将 rgb 三元组变成 numpy 数组
        c = np.array(mcolors.to_rgb(color))
        # 黑色是 [0, 0, 0], 白色是 [1, 1, 1]
        white = np.array([1, 1, 1])
        # 新颜色 = 原颜色 * factor + 白色 * (1 − factor)
        return tuple(c * factor + white * (1 - factor))

    # 随机采样: 浅色颜色组
    random_colors = [lighten_color(c, 0.55) for c in group_colors]
    # 核心集采样: 深色颜色组
    coreset_colors = group_colors

    # 设置画布的大小
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=120)
    # fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=120)
    x = np.arange(len(models))
    width = 0.30

    # 绘制随机采样的柱状图
    random_bars = ax.bar(x - width / 2, random, width, color=random_colors, edgecolor='white',
                         linewidth=0.8, hatch='//', label='Random', zorder=1)
    # 绘制核心集采样的柱状图
    coreset_bars = ax.bar(x + width / 2, coreset, width, color=coreset_colors, edgecolor='white',
                          linewidth=0.8, hatch='xx', label='Coreset', zorder=1)

    # 绘制随机采样的虚线连接
    ax.plot(x - width / 2, random, linestyle='--', linewidth=2.5, color='#fd4402',
            alpha=0.95, zorder=4)

    # 绘制核心集采样的虚线连接
    ax.plot(x + width / 2, coreset, linestyle='--', linewidth=2.5, color='#026302',
            alpha=0.95, zorder=4)

    # 设置数值标注的字体大小
    value_fontsize = 16

    # 设置文字背景框的属性
    text_bbox = dict(
        boxstyle='square,pad=0.12',  # 设置框的形状和内边距
        facecolor='white',  # 设置框内部填充颜色
        edgecolor='none',  # 设置边框线的颜色
        alpha=0.55  # 设置透明度
    )

    offsets_random = [1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 3.0]
    offsets_coreset = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.6]

    # 设置 random_bars 上的数值标注
    for i, bar in enumerate(random_bars):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + offsets_random[i], f'{h:.1f}', ha='center', va='bottom',
            fontsize=value_fontsize,
            bbox=text_bbox,  # 给文字添加背景框
            zorder=5)

    # 设置 coreset_bars 上的数值标注
    for i, bar in enumerate(coreset_bars):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + offsets_coreset[i], f'{h:.1f}', ha='center', va='bottom',
            fontsize=value_fontsize,
            bbox=text_bbox,  # 给文字添加背景框
            zorder=5)

    ax.set_ylabel('AVG FPR95 (%) ↓', fontsize=18)  # 设置 y 轴标题
    ax.set_xticks(x)  # 设置 x 轴刻度位置
    ax.set_xticklabels(models, fontsize=16)  # 设置 x 轴刻度标签
    ax.set_ylim(15, 50)  # 设置 y 轴的显示范围
    ax.set_yticks(np.arange(20, 51, 5))  # # 设置 y 轴刻度位置
    ax.tick_params(axis='y', labelsize=16)  # 设置 y 轴刻度字体大小

    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)  # 显示 y 轴网格
    ax.set_axisbelow(True)  # 网格置于底层显示

    ax.spines['top'].set_visible(False)  # 去除顶部边框线
    ax.spines['right'].set_visible(False)  # 去除右边框线

    # 把 legend 单独自定义成 "白底 + 黑色花纹 + 边框" 的样式
    legend_handles = [
        Patch(facecolor='white', edgecolor='black', hatch='//', label='Random'),
        Patch(facecolor='white', edgecolor='black', hatch='xx', label='Coreset'),
    ]

    # 添加图例
    # loc="upper left" 将图例放置在图像的顶部左侧
    # bbox_to_anchor=(0.5, 1.053) 以图表的中心 (0.5) 为基准, 向上移动到 1.15 的位置
    # ncol=2 将图例分成 2 列, 方便在图表顶部横向排列。
    # columnspacing=1 多列图例之间的间距为 1
    # frameon=False 不显示边框
    # handlelength=1.6 图例标记的长度设为 1.6 (小色块)
    # handleheight=0.6 图例标记的高度设为 0.6 (小色块)
    ax.legend(loc='upper right', ncol=2, frameon=False,
              fontsize=18, handles=legend_handles, handlelength=1.6, handleheight=0.8,
              columnspacing=1)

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

    # 设置左下角平滑波浪"断轴"标记
    # yy1 = np.linspace(0.005, 0.040, 120)
    # xx1 = 0.0004 + 0.002 * np.sin(np.linspace(-0.4 * np.pi, 2.4 * np.pi, 120))
    #
    # yy2 = np.linspace(0.030, 0.065, 120)
    # xx2 = 0.0004 + 0.002 * np.sin(np.linspace(-0.4 * np.pi, 2.4 * np.pi, 120))
    #
    # ax.plot(xx1, yy1, transform=ax.transAxes, color='black', lw=1.8, clip_on=False)
    # ax.plot(xx2, yy2, transform=ax.transAxes, color='black', lw=1.8, clip_on=False)

    plt.tight_layout()

    # 保存图片
    plt.savefig(f'./visualize/sampler_rate.png', dpi=300)
    # 保存 PDF
    plt.savefig(f'./visualize/sampler_rate.pdf', dpi=300)


if __name__ == '__main__':
    visualize_sampler_rate()