# Webots 复杂地形小车自主导航

基于 Webots、Gymnasium 和 Stable-Baselines3 的仿真项目：让 Pioneer 3-AT 四驱小车在起伏地形和树木障碍中学习驶向目标点。仓库包含一个可用于 PPO 训练的 25 m × 25 m 场景，以及一个约 100 m × 100 m 的大场景探索版本。项目演示文稿介绍了场景设计、传感器配置、奖励机制和 YOLOv8 目标检测实验。

> **当前状态**：25 m 场景配有训练与测试脚本；100 m 场景仍是探索版本，场景节点与对应环境代码尚未完全对齐。仓库没有随附训练权重，首次复现需要自行训练。下方演示素材由项目作者补充。

## 演示

<!-- 在此处放入你的 GIF，例如：![小车避障并到达目标](assets/demo.gif) -->

<!-- 在此处放入你的图片，例如：![Webots 场景截图](assets/world-overview.png) -->

## 项目做了什么

- 在 Webots 中配置 Pioneer 3-AT、起伏地形、树木、边界与目标点，使用 Supervisor 控制仿真重置。
- 将 GPS、Compass、IMU 和 160 × 90 深度相机的数据整理为 38 维观测：目标距离与方向 3 维、深度采样 32 维、速度 2 维、俯仰角 1 维。
- 将 PPO 的两个连续动作映射为线速度和角速度，再换算为四轮差速控制指令。
- 设计终点、翻车、碰撞、卡住和越界的终止条件，并加入距离、朝向、坡度、障碍物距离及转向幅度等过程奖励。
- 在大场景实验中加入相机图像的 YOLOv8s 检测。当前检测结果打印到控制台，**尚未作为 PPO 的观测输入或控制信号**。

这些内容对应的能力包括：机器人仿真建模、多传感器数据处理、Gymnasium 环境封装、强化学习训练、奖励设计、差速运动控制和计算机视觉集成实验。

## 仓库结构

```text
worlds_little/worlds/e-puck_line_demo.wbt  # 25 m 训练场景（文件名沿用早期版本）
worlds_little/project/littleworld/
  model.py                            # Gymnasium 环境、传感器观测和奖励
  train.py                            # PPO 训练与 checkpoint 保存
  test.py                             # 训练后演示
worlds/moose_demo.wbt                 # 约 100 m 大场景探索版本
project/project_3at/
  model.py                            # 大场景环境与 YOLO 调用
  inference.py                        # 大场景推理脚本
  yolo_model.py                       # 相机帧检测与结果输出
  generate_hill.py                    # 地形高度数据生成实验
assets/                               # 预留演示 GIF 和截图
```

## 复现 25 m 场景

1. 安装 Webots 和 Python 依赖。场景文件标注为 Webots `R2021a`；当前机器上的实际兼容版本尚未验证。确保运行脚本的 Python 可以导入 Webots 提供的 `controller` 模块。
2. 在 Python 环境中安装训练依赖：

   ```bash
   python -m pip install numpy gymnasium "stable-baselines3[extra]"
   ```

3. 用 Webots 打开 `worlds_little/worlds/e-puck_line_demo.wbt`，保持仿真运行。该场景将 Pioneer 3-AT 控制器设为 `<extern>`，训练脚本需要连接到运行中的 Webots 实例。
4. 在 `worlds_little/project/littleworld` 目录运行：

   ```bash
   python train.py
   ```

   脚本计划训练 500,000 个时间步，并在 `models/Webots_PPO_Car/` 保存 checkpoint 和最终权重，在 `logs/tensorboard/` 保存训练日志。中断时也会尝试保存当前模型。
5. 训练完成后，在同一目录运行 `python test.py` 进行演示；也可运行 `tensorboard --logdir logs/tensorboard` 查看日志。

> 训练和演示需要 Webots 图形仿真及其 Python 控制器接口；本仓库尚未提供无 Webots 的单元测试或自动评估数据。模型输出会随随机种子、训练过程和软件版本变化。

## 大场景与视觉实验

`worlds/moose_demo.wbt` 使用 ElevationGrid 构建大尺度地形；`project/project_3at/model.py` 尝试在该场景中沿用 PPO 控制，并每 10 个环境步执行一次 YOLOv8s 检测。运行视觉部分还需安装 `ultralytics`、`opencv-python` 和 PyTorch，并准备 `yolov8s.pt` 权重。

**已知待修复点**：大场景中的 `UNEVE_TERRAIN` 是 `Solid`，而环境代码读取它的 `randomSeed` 字段；两者当前不匹配。场景还包含指向作者电脑图片目录的绝对路径。大场景脚本因此不能作为开箱即用的训练流程。演示文稿中的 100 m 场景与 25 m PPO 训练场景也应分别理解，不能将二者的训练结果直接等同。

## 后续计划

- 统一大场景的地形节点、边界和随机重置逻辑，移除本机绝对路径。
- 增加独立评估脚本，记录到达率、碰撞率和平均路径长度。
- 验证 YOLO 检测如何进入策略观测或安全控制，而不只是在控制台输出。
- 补充可公开的演示 GIF、场景截图与训练曲线。

## 素材与权重

训练 checkpoint、TensorBoard 日志、下载的 YOLO 权重和本地演示文稿由 `.gitignore` 排除，以保持仓库轻量。若将来公开预训练模型，建议通过 GitHub Release 单独提供，并写明 Webots、Python 与依赖版本。提交演示图片前请确认地形图和第三方素材的使用许可。
