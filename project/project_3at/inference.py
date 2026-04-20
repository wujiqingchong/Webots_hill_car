import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
import cv2

# 导入你写的环境类
from model import WebotsGridCarEnv

#大型山脉

def enjoy():
    # 1. 初始化环境 (建议把 size 保持和训练时一致)
    raw_env = WebotsGridCarEnv(size=100)
    # 包装环境（必须和训练时的包装逻辑一致，否则模型会因为数据格式报错）
    env = Monitor(raw_env)
    env = DummyVecEnv([lambda: env])

    # 2. 模型路径 (指向你训练出来的最终模型)
    model_path = "models/Webots_PPO_Car/ppo_webots_final"

    try:
        # 3. 加载模型
        print(f">>> 正在加载模型: {model_path}")
        model = PPO.load(model_path, env=env)

        # 4. 开始演示
        obs = env.reset()
        print(">>> 演示开始！按下 Ctrl+C 可以退出。")

        # 记录运行轮数
        episodes = 0
        while episodes < 10:  # 连续跑 10 局测试
            # 使用模型进行预测
            # deterministic=True 非常重要，它会让模型选择概率最大的最优动作，而不是随机采样
            action, _states = model.predict(obs, deterministic=True)

            # 执行动作
            obs, rewards, dones, infos = env.step(action)

            # 渲染/等待（可选，如果你觉得 Webots 跑得太快看不清，可以加微小的 sleep）
            time.sleep(0.01)

            if dones[0]:
                episodes += 1
                print(f"Episode {episodes} finished. Reward: {rewards[0]}")
                obs = env.reset()

    except KeyboardInterrupt:
        print("\n>>> 演示被用户手动停止")
    finally:
        raw_env.close()
        print(">>> 环境已关闭")


if __name__ == "__main__":
    enjoy()