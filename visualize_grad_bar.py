import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager as fm


def visualize_gradient_bar():

    # 设置 Times New Roman 字体
    font_path = ['/home/zrf/Fonts/times.ttf', '/home/zrf/Fonts/timesbd.ttf']
    for path in font_path:
        fm.fontManager.addfont(path)
    times_new_roman = fm.FontProperties(fname=font_path[0]).get_name()
    # 全局设置默认字体
    rcParams['font.family'] = times_new_roman

    grad_ours = 4.8e-03
    grad_dream = 7e-04

    fig, ax = plt.subplots(figsize=(3, 4), dpi=500)

    x = np.array([0.05, 0.25])
    labels = ["Ours", "DreamOOD"]
    values = [grad_ours, grad_dream]
    colors = ["#d1dbc0", "#fca74f"]
    height = 0.08

    bars = ax.barh(
        x,  # 每个柱子在 x 轴上的位置
        values,  # 表示每个柱子的高度
        height=height,  # 柱子的宽度
        edgecolor='black',  # 柱子的边框颜色
        linewidth=1.0,  # 柱子边框的线宽
        hatch='//',
    )
    bars[0].set_facecolor(colors[0])  # 设置图形内部的填充颜色
    bars[1].set_facecolor(colors[1])  # 设置图形内部的填充颜色

    # ax.set_ylim(-0.08, 0.38)
    # ax.set_xlim(0, 0.006)
    ax.set_xticks(x)  # 设置 x 轴刻度位置
    ax.set_xticklabels(labels, fontsize=12)  # 设置 x 轴刻度标签

    ax.spines["top"].set_visible(False)  # 去掉上边框
    ax.spines["right"].set_visible(False)  # 去掉右边框
    ax.spines["left"].set_linewidth(1)  # 设置左边框的线宽
    ax.spines["bottom"].set_linewidth(1)  # 设置下边框的线宽
    ax.tick_params(axis='y', labelsize=12)  # 设置 y 轴刻度线 的样式
    ax.tick_params(axis="x", labelsize=12)  # 设置 x 轴刻度线 的样式

    ax.text(x[0], grad_ours + 0.00015, "4.8e-03", ha="center", va="bottom", fontsize=12)
    ax.text(x[1], grad_dream + 0.00015, "7e-04", ha="center", va="bottom", fontsize=12)

    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)  # 显示 y 轴网格
    ax.set_axisbelow(True)  # 网格置于底层显示

    plt.savefig("./visualize/gradient_bar.png", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    visualize_gradient_bar()
