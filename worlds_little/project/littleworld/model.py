import numpy as np
import gymnasium as gym
from gymnasium import spaces
from controller import Supervisor

class WebotsGridCarEnv(gym.Env):
    def __init__(self, size: int = 25):
        super().__init__()
        # 1. 初始化 Webots Supervisor
        self.robot = Supervisor()
        self.timestep = int(self.robot.getBasicTimeStep())

        self.size = size

        # 2. 获取设备句柄
        # 机器人 DEF 名为 "PIONEER_3AT"
        self.robot_node = self.robot.getSelf()
        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")

        # 增加对 UnevenTerrain 节点的句柄获取，用于 reset 时改高度
        self.terrain_node = self.robot.getFromDef("UNEVE_TERRAIN")
        self.seed_field = self.terrain_node.getField("randomSeed")

        # 获取电机 (Pioneer 3-AT 四轮)
        self.motors = []
        for name in ['front left wheel', 'front right wheel', 'back left wheel', 'back right wheel']:
            m = self.robot.getDevice(name)
            m.setPosition(float('inf'))
            m.setVelocity(0.0)
            self.motors.append(m)

        # 获取传感器
        self.rangefinder = self.robot.getDevice("range-finder")
        self.rangefinder.enable(self.timestep)
        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        # 获取 13 个障碍物节点 (假设 DEF 为 OBS0, OBS1...OBS12)
        self.obs_nodes = []
        for i in range(13):
            node = self.robot.getFromDef(f"OBSTACLE{i}")
            if node: self.obs_nodes.append(node)

        # 观察空间增加：16路采样 + 目标距 + 目标角 + 自身当前线速 + 自身当前角速 = 20维
        self.observation_space = spaces.Box(low=-1, high=1, shape=(20,), dtype=np.float32)
        # 维度 0: 线速度映射 (前进/后退)
        # 维度 1: 角速度映射 (左转/右转)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )

        # 物理限制（参考 Pioneer 3-AT 性能）
        self.max_linear_speed = 0.5  # m/s
        self.max_angular_speed = 1.0  # rad/s
        self.wheel_base = 0.4  # 轮距，Pioneer 3-AT 约为 0.4m
        self.wheel_radius = 0.11  # 轮子半径

        self.current_v = 0.0
        self.current_omega = 0.0

    def _get_real_pose(self):
        """从 GPS 和 Compass 获取真实位置和朝向
            Returns :位置、方向角
        """
        pos = self.gps.getValues()  # [x, y, z]
        # Webots 平面通常是 XZ，我们映射到 2D 坐标
        # 偏移 +10 是为了把 Webots 的 (-10, 10) 映射到 Env 的 (0, 20)
        x, z = pos[0] + 12.5, pos[2] + 12.5

        # 计算朝向角 (rad)
        com = self.compass.getValues()
        theta = np.arctan2(com[2], com[0])
        return np.array([x, z]), theta

    def _get_obs(self):
        # agent_pos 应该是 [x, y, z]，其中 y 是高度
        agent_pos, agent_theta = self._get_real_pose()

        # 获取小车的 3D 姿态（除了偏航角 theta，还需要俯仰角 pitch）
        # 假设你通过惯性传感器或 Supervisor 获取到俯仰角
        # pitch > 0 表示上坡，pitch < 0 表示下坡
        agent_pitch = self._get_pitch()

        # 1. 计算目标的 3D 相对位置
        # 假设 self.goal_pos 现在是 [x, y, z]
        vec_to_goal = self.goal_pos - agent_pos
        dist_goal_3d = np.linalg.norm(vec_to_goal)

        # 水平角度偏差 (Yaw Error)
        angle_to_goal_h = self._normalize_angle(np.arctan2(vec_to_goal[2], vec_to_goal[0]) - agent_theta)

        # 垂直角度偏差 (Pitch Error) - 告诉小车目标在上方还是下方
        # 使用 arcsin(Δy / dist) 得到弧度
        angle_to_goal_v = np.arcsin(np.clip(vec_to_goal[1] / (dist_goal_3d + 1e-6), -1, 1))

        # 2. Rangefinder 16路采样（深度信息天然包含了一定的地形起伏）
        raw_range_data = self.rangefinder.getRangeImage()
        width = self.rangefinder.getWidth()
        indices = np.linspace(0, width - 1, 16).astype(int)
        # Rangefinder 读数越大代表越远，这里进行归一化
        scan_ranges = [np.clip(raw_range_data[i] / self.rangefinder.getMaxRange(), 0, 1) for i in indices]

        # 3. 自身物理状态
        norm_v = self.current_v / self.max_linear_speed
        norm_omega = self.current_omega / self.max_angular_speed
        # 归一化俯仰角（假设最大安全坡度为 45度，即 0.78 rad）
        norm_pitch = np.clip(agent_pitch / 0.78, -1, 1)

        # 拼接观测向量
        return np.concatenate([
            [np.clip(dist_goal_3d / 35.0, 0, 1)],  # 考虑到 25x25 加上 4m 高度，对角线变长了
            [angle_to_goal_h / np.pi],  # 归一化到 [-1, 1]
            [angle_to_goal_v / (np.pi / 2)],  # 垂直偏差归一化
            scan_ranges,  # 16路深度
            [norm_v, norm_omega],  # 速度
            [norm_pitch]  # 坡度感官
        ]).astype(np.float32)

    def step(self, action):
        # 1. 执行动作：将 v, omega 转换为轮速
        target_v = ((action[0] + 1.0) / 2.0) * self.max_linear_speed
        target_omega = action[1] * self.max_angular_speed

        # 差速模型公式
        v_l = float((target_v - target_omega * self.wheel_base / 2.0) / self.wheel_radius)
        v_r = float((target_v + target_omega * self.wheel_base / 2.0) / self.wheel_radius)

        # 设置电机速度
        self.motors[0].setVelocity(v_l)  # 左前
        self.motors[1].setVelocity(v_r)  # 右前
        self.motors[2].setVelocity(v_l)  # 左后
        self.motors[3].setVelocity(v_r)  # 右后

        # Webots 仿真步进
        # self.robot.step(self.timestep)
        # 在 step 中执行多次物理步进
        for _ in range(4):  # 一个 RL Step 包含 4 个仿真步进
            if self.robot.step(self.timestep) == -1:
                break

        self.current_v, self.current_omega = target_v, target_omega

        # 2. 获取新状态并计算奖励
        agent_pos, agent_theta = self._get_real_pose()
        new_dist = np.linalg.norm(agent_pos - self.goal_pos)

        # 碰撞与边界检查
        terminated = False
        raw_range = self.rangefinder.getRangeImage()
        # 直接使用 numpy 处理，速度提升 100 倍
        min_dist = np.min(raw_range)

        # --- 第一优先级：终点判定 (必须最先判断，且独立于其他奖励) ---
        if new_dist < 0.8: #原来是0.8
            reward = 100.0
            terminated = True
            print("Goal Reached!")
            return self._get_obs(), float(reward), terminated, False, {}

        # --- 第二优先级：死亡判定 (撞墙或撞障) ---
        # 物理边界检查 (墙)
        out_of_bounds = not (0.2 < agent_pos[0] < 19.8 and 0.2 < agent_pos[1] < 19.8)
        # 传感器碰撞检查 (障碍物)
        collision = min_dist < 0.28

        if out_of_bounds or collision:
            reward = -30.0
            terminated = True
            if out_of_bounds:
                print("Hit Wall!")
            else:
                print("Hit Obstacle!")
            return self._get_obs(), float(reward), terminated, False, {}

        # --- 第三阶段：过程奖励计算 (仅在没结束时运行) ---
        # 1. 基础距离奖
        reward = (self.prev_dist - new_dist) * 12.0
        self.prev_dist = new_dist
        # 航向奖励
        angle_diff = abs(self._normalize_angle(np.arctan2(self.goal_pos[1] - agent_pos[1],
                                                          self.goal_pos[0] - agent_pos[0]) - agent_theta))
        if target_v > 0.05:
            reward += 0.1 * (1.0 - angle_diff) * (target_v / self.max_linear_speed)

        # 3. 近场磁铁引导 (这是额外的加成，不使用 elif)
        if new_dist < 3.0:
            reward += 10.0 * (2.0 - new_dist)

        # 4.非线性压力场：距离越近，痛苦程度指数级上升
        if min_dist < 0.6:
            reward -= 0.5 * (0.6 - min_dist) ** 2  # 平方惩罚

        return self._get_obs(), float(reward), terminated, False, {}

    def _normalize_angle(self, angle):
        """将角度映射到 [-1, 1] 对应 [-pi, pi]"""
        while angle > np.pi: angle -= 2 * np.pi
        while angle < -np.pi: angle += 2 * np.pi
        return angle / np.pi

    def reset(self, seed=None, options=None):
        # 这里的 super().reset 会处理 self.np_random 的初始化
        super().reset(seed=seed)

        # 初始化重置计数器（如果不存在）
        if not hasattr(self, 'reset_counter'):
            self.reset_counter = 0

        # 只有在第一轮，或者每隔 20 轮时，才真正重置地形和树木
        # 这样可以节省大量等待物理沉降的 step 时间
        should_heavy_reset = (self.reset_counter % 20 == 0)
        self.reset_counter += 1

        if should_heavy_reset:
            # 1. 动态变换地形：每 20 轮换一个坑洼布局
            new_seed = self.np_random.randint(0, 9999)
            self.seed_field.setSFInt32(int(new_seed))

            # 2. 随机移动 13 棵树并“物理沉降”
            for node in self.obs_nodes:
                nx = self.np_random.uniform(-11, 11)
                nz = self.np_random.uniform(-11, 11)

                # 避开中心起点（Pioneer 3-AT 所在地）
                while np.linalg.norm([nx, nz]) < 3.5:
                    nx = self.np_random.uniform(-11, 11)
                    nz = self.np_random.uniform(-11, 11)

                # 高度设为 4.1（略高于 4 米最大坡高），并重置旋转确保垂直
                node.getField("translation").setSFVec3f([float(nx), 4.1, float(nz)])
                node.getField("rotation").setSFRotation([0, 1, 0, 0])
                node.resetPhysics()

            # 3. 执行仿真让树木落稳（4 米落差建议给 50 步更保险）
            for _ in range(50):
                self.robot.step(self.timestep)

        # --- 以下是每一轮 Episode 都要执行的轻量重置 ---

        # 4. 重置小车位置
        # 即使地形没变，小车的起点也可以稍微加一点随机扰动，增加泛化性
        start_x = self.np_random.uniform(-0.5, 0.5)
        start_z = self.np_random.uniform(-0.5, 0.5)
        self.trans_field.setSFVec3f([start_x, 0.5, start_z])
        self.robot_node.resetPhysics()

        # 5. 随机放置目标点 (Goal)
        # 注意：如果你的目标点也是 Solid，记得也要给它设置高度或物理沉降
        gx = self.np_random.uniform(-11, 11)
        gz = self.np_random.uniform(-11, 11)
        # 确保目标点不要刷在树中间或者离小车太近
        self.goal_pos = np.array([gx, gz])
        # 如果目标点节点存在，更新它的位置（这里假设你有 goal_node）
        if hasattr(self, 'goal_node'):
            self.goal_node.getField("translation").setSFVec3f([gx, 1.0, gz])

        # 6. 获取沉降后的真实位置并计算初始距离
        agent_pos, _ = self._get_real_pose()
        # 假设 goal_pos 是 2D 坐标，计算 2D 欧氏距离
        self.prev_dist = np.linalg.norm(agent_pos[:2] - self.goal_pos)

        return self._get_obs(), {}

