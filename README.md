## 项目简介 | Introduction

本项目实现了一个基于 Webots 的机器人仿真项目：让 Pioneer 3-AT 小车在起伏地形中感知周围环境、避开障碍，并自主驶向目标点。项目以野外巡检为应用背景，探索坡地、障碍物和传感器信息共同作用下的导航决策。

## 项目展示 | Display

<p align="center">
    <img src="assets/仿真环境坡地.png" width="800">
        <br>
    <em>webots仿真环境坡地</em>
</p>

<p align="center">
    <img src="assets/Video_car_hill.gif" width="800">
        <br>
    <em>运行效果</em>
</p>


## 项目内容 | Content

- **搭建仿真环境**：在 Webots 中创建起伏地形、树木障碍、边界和目标点，并使用四轮驱动的 Pioneer 3-AT 小车执行导航任务。
- **实现环境感知**：融合深度相机、GPS、compass和 IMU 信息，让小车获得前方障碍距离、目标方位、运动状态和车身姿态。
- **构建导航策略**：将仿真封装为 Gymnasium 环境，使用 PPO 强化学习探索小车的速度与转向控制。
- **约束行驶行为**：通过到达目标、碰撞、翻车、越界、原地打转等条件，以及距离、朝向、坡度和避障奖励，引导小车更稳定地驶向终点。
- **探索视觉识别**：接入 YOLOv8s，对相机画面中的目标进行检测。


## 技术与架构 | Technical Approach

**技术栈**：Webots · Gymnasium · Stable-Baselines3 / PPO · YOLOv8s · OpenCV

```mermaid
flowchart TD
    A["Webots 场景与 Pioneer 3-AT"] --> B["RangeFinder + GPS + Compass + IMU"]
    B --> C["Gymnasium 环境<br/>传感器处理、状态构建、奖励与终止判断"]
    C --> D["PPO 策略<br/>输出线速度与角速度"]
    D --> E["差速控制<br/>转换为四个车轮的速度指令"]
    E --> A

    S["Supervisor<br/>重置小车、障碍和目标"] --> A

    A --> F["Camera 图像"]
    F --> G["YOLOv8s 目标检测"]
    G --> H["检测结果输出"]
```

## 许可 | License

本项目原创代码及场景修改部分采用 [Apache License 2.0](LICENSE)。Webots 内置模型、示例资源及 `assets/` 中的展示图片与 GIF 不因本仓库的许可证而改变其原有权利归属；复用这些素材前请分别核对其许可。
