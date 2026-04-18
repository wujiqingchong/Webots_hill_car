import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

# 假设你的环境文件名叫 webots_env.py
from model import WebotsGridCarEnv


def train():
    # 1. 初始化环境
    # 注意：在 Webots 中运行训练时，通常只能开启 1 个环境实例（DummyVecEnv）
    # 因为 Webots 仿真窗口通常是单实例的
    raw_env = WebotsGridCarEnv(size=20)
    env = Monitor(raw_env)
    env = DummyVecEnv([lambda: env])

    # 2. 路径配置
    model_dir = "models/Webots_PPO_Car"
    log_dir = "logs/tensorboard"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(f"{model_dir}/checkpoints/", exist_ok=True)

    final_model_path = os.path.join(model_dir, "ppo_webots_final")

    # 3. 加载或新建模型
    if os.path.exists(final_model_path + ".zip"):
        print(">>> 检测到现有模型，正在加载并继续训练...")
        # 续练时，SB3 会自动处理策略网络和环境的匹配
        model = PPO.load(final_model_path, env=env, device="cpu")
    else:
        print(">>> 未发现历史模型，启动全新训练任务...")
        model = PPO(
            policy="MlpPolicy",  # 我们的观察空间是 20 维向量，适合 MLP
            env=env,
            learning_rate=3e-4,  # 标准 PPO 学习率
            n_steps=2048,  # 每次更新前收集的步数
            batch_size=64,  # 每次梯度下降的样本量
            n_epochs=10,  # 每次更新迭代次数
            gamma=0.99,  # 折扣因子
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,  # 熵系数，由于是连续动作空间，设置较小值防止动作乱抖
            verbose=1,
            tensorboard_log=log_dir,
            device="cpu"  # 保持在 cpu 运行以减少内存拷贝开销
        )

    # 4. 配置自动保存（Checkpoint）
    # 在 Webots 中，仿真速度取决于物理复杂度。20000 步是一个不错的保存周期。
    checkpoint_callback = CheckpointCallback(
        save_freq=20000,
        save_path=f"{model_dir}/checkpoints/",
        name_prefix="ppo_webots"
    )

    # 5. 执行训练
    print(f">>> 训练开始。你可以运行 'tensorboard --logdir {log_dir}' 查看进度。")
    try:
        model.learn(
            total_timesteps=90000,  # 建议至少 100 万步，因为 20x20 地图较复杂
            callback=checkpoint_callback,
            tb_log_name="PPO_Webots_v1",
            reset_num_timesteps=False,  # 设为 False 保证续练时时间轴连续
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n>>> 训练被手动中断（Ctrl+C）...")
    finally:
        # 6. 安全保存
        model.save(final_model_path)
        print(f">>> 模型已保存至: {final_model_path}")
        # 在 Webots 中关闭环境
        raw_env.close()


if __name__ == "__main__":
    train()