import numpy as np
import random

# 参数设置
dim = 65  # 65x65 网格
center = dim // 2  # 中心点索引
max_height = 5.0  # 坡顶高度 (米) - 满足你的要求
plateau_radius = 7  # 坡顶平坦区域的半径 (格) - 稍微放大一点，更显平坦
slope_spread = 15.0  # 坡度的缓急程度 (值越大越平缓，针对5米高度需要更缓)
surround_noise = 0.8  # 坡底周围的随机起伏幅度 (米) - 满足你的要求

# 初始化高度矩阵
heights = np.zeros((dim, dim))

for i in range(dim):
    for j in range(dim):
        # 计算当前点到中心的距离
        dist = np.sqrt((i - center) ** 2 + (j - center) ** 2)

        # 1. 生成基础平滑坡度
        if dist <= plateau_radius:
            h_base = max_height
        else:
            h_base = max_height * np.exp(-(dist - plateau_radius) ** 2 / (2 * slope_spread ** 2))
            # 过滤掉极小的波动
            h_base = h_base if h_base > 0.05 else 0

        # 2. 叠加不规则起伏 (噪声)
        if h_base == max_height:
            # 坡顶保持绝对平坦
            noise = 0
        elif h_base > 0.5:
            # 坡道过渡区：引入微小波动，模拟不平整的土坡
            noise = random.uniform(-0.1, 0.1)
        else:
            # 坡底周围：引入较大波动，制造坑洼和土丘
            noise = random.uniform(-surround_noise, surround_noise)

        # 3. 最终高度
        final_h = h_base + noise

        # 确保高度不为负值（掉出世界）
        heights[i, j] = max(0, final_h)

# 展平为一维列表并保存
flat_heights = heights.flatten()
with open("height_data_rugged.txt", "w") as f:
    # 格式化为 Webots height 属性需要的空格分隔字符串
    f.write(" ".join([f"{h:.3f}" for h in flat_heights]))

print(
    f"成功生成 {len(flat_heights)} 个复杂地形数据！请打开 height_data_rugged.txt 复制全部内容，并用'注入法'替换 .wbt 文件。")