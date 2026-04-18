from PIL import Image, ImageFilter  # 导入过滤器用于平滑
import numpy as np

# 1. 加载图片并转为灰度
img_path = "9.1_cut.png"
img = Image.open(img_path).convert('L')

# 2. 缩放到 81x81 (适配 100m x 100m 的适中分辨率)
target_dim = 81
# 先缩放，再加一点高斯模糊（radius=1），这能解决你担心的“太粗糙”或“棱角太硬”的问题
img = img.resize((target_dim, target_dim), Image.Resampling.LANCZOS)
img = img.filter(ImageFilter.GaussianBlur(radius=0.1))

data = np.array(img).astype(float)

# 3. 核心逻辑：归一化并映射到 20.0 米
current_max = np.max(data)
current_min = np.min(data)

if current_max > current_min:
    heights = ((data - current_min) / (current_max - current_min)) * 10.0
else:
    heights = np.zeros_like(data)

# --- 【关键对齐步骤】 ---
# Webots 的 ElevationGrid 填充顺序通常是 [z向行][x向列]
# 图像矩阵通常是 [行][列]，有时需要垂直翻转才能在仿真里对应图片的方位
heights = np.flipud(heights) # 垂直翻转，确保图片上方对应 Webots 的 Z 轴深处
# -----------------------

# 4. 导出数据
# 注意：不需要转置，直接 flatten 配合 81x81 的维度即可
height_list = heights.flatten()

with open("normalized_heights.txt", "w") as f:
    f.write(" ".join([f"{h:.3f}" for h in height_list]))

print(f"--- 处理完成 ---")
print(f"目标分辨率: {target_dim}x{target_dim}")
print(f"映射高度: 0.00m -> 20.00m")
print(f"生成数据量: {len(height_list)} (请确保 Webots 中 xDimension/zDimension 设为 81)")
print(f"提示：如果地形方位反了，请在脚本中注释掉或增加 np.fliplr() 翻转")