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

        # 2. 获取机器人句柄
        self.robot_node = self.robot.getSelf()
        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")

        # 地形句柄 (注意：检查你的 DEF 是否真的是 UNEVE_TERRAIN 少个 N)
        self.terrain_node = self.robot.getFromDef("UNEVE_TERRAIN")
        self.seed_field = self.terrain_node.getField("randomSeed")

        # 3. 获取目标点（光柱）句柄
        self.goal_node = self.robot.getFromDef("GOAL_MARKER")
        self.goal_pos = np.array([0.0, 0.0, 0.0])  # 存储 3D 坐标

        # 4. 获取电机 (Pioneer 3-AT)
        self.motors = []
        for name in ['front left wheel', 'front right wheel', 'back left wheel', 'back right wheel']:
            m = self.robot.getDevice(name)
            m.setPosition(float('inf'))
            m.setVelocity(0.0)
            self.motors.append(m)

        # 5. 获取传感器
        self.rangefinder = self.robot.getDevice("range-finder")
        self.rangefinder.enable(self.timestep)
        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        # 新增：IMU 传感器用于感知坡度（需要在 Webots 中给小车加一个 InertialUnit 节点）
        self.imu = self.robot.getDevice("inertial unit")
        if self.imu:
            self.imu.enable(self.timestep)

        # 6. 获取 11 棵树的句柄
        self.obs_nodes = []
        for i in range(11):  # 对应你说的 13 棵树
            node = self.robot.getFromDef(f"OBSTACLE{i}")
            if node:
                self.obs_nodes.append(node)

        # 7. 观测空间 (22维)
        # 目标(3)+Rangefinder(16)+速度(2)+俯仰角(1) = 22
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(38,), dtype=np.float32)

        # 动作空间保持不变
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )

        # 8. 机器人物理结构参数 (Pioneer 3-AT 标准值)
        self.wheel_radius = 0.11  # 轮子半径 (米)
        self.wheel_base = 0.4  # 左右轮间距 (米)

        # 8. 物理限制
        self.max_linear_speed = 0.5
        self.max_angular_speed = 1.0

        # 内部状态记录
        self.current_v = 0.0
        self.current_omega = 0.0
        self.reset_counter = 0  # 用于每 20 轮变换地形

        # 记录上一次的位置，初始设为 None
        self.prev_agent_pos = None
        # 记录卡住的步数
        self.stuck_steps = 0
        # 记录最近 50 步的角速度符号(防兜圈)
        self.direction_history = []

    def _get_real_pose(self):
        """获取 3D 坐标和偏航角(Yaw)"""
        pos = self.gps.getValues()  # [x, y, z] 原生坐标

        # 获取朝向角 (Yaw)
        com = self.compass.getValues()
        # Webots 中 Y 是向上，水平面是 XZ
        # 所以 arctan2(z, x) 得到的是在地平面上的朝向
        theta = np.arctan2(com[2], com[0])

        return np.array(pos), theta  # 直接返回 [x, y, z] 和 theta

    def _get_obs(self):
        # 1. 获取 3D 位置 [x, y, z] 和 朝向
        agent_pos, agent_theta = self._get_real_pose()

        # 2. 目标向量计算
        vec_to_goal = self.goal_pos - agent_pos
        dist_h = np.linalg.norm([vec_to_goal[0], vec_to_goal[2]])
        dist_3d = np.linalg.norm(vec_to_goal)

        # 3. 角度偏差
        angle_to_goal_h = self._normalize_angle(np.arctan2(vec_to_goal[2], vec_to_goal[0]) - agent_theta)
        angle_to_goal_v = np.arctan2(vec_to_goal[1], dist_h + 1e-6)

        # 4. 获取坡度感官
        agent_pitch = self._get_pitch()

        # 5. Rangefinder 双层采样 (针对 160x90 优化)
        # getRangeImageArray 返回 [width][height]，转置后 raw_range_2d 为 (90, 160)
        raw_range_2d = np.array(self.rangefinder.getRangeImageArray()).T
        max_r = self.rangefinder.getMaxRange()

        # 水平方向采样 16 路 (每隔 10 个像素取一个)
        col_indices = np.linspace(0, 159, 16).astype(int)

        # --- 垂直行选择策略 ---
        # row_upper (30行): 位于视野上部，专门看树干。即便小车抬头，也能看到远处的障碍。
        row_upper = 30
        # row_lower (75行): 位于视野下部。在 90 像素的总高度中，75 行正好能看到前方 1-2 米处的地面。
        row_lower = 75

        scan_upper = [np.clip(raw_range_2d[row_upper, c] / max_r, 0, 1) for c in col_indices]
        scan_lower = [np.clip(raw_range_2d[row_lower, c] / max_r, 0, 1) for c in col_indices]

        scan_ranges_32 = np.concatenate([scan_upper, scan_lower])

        # 6. 状态归一化
        norm_v = self.current_v / self.max_linear_speed
        norm_omega = self.current_omega / self.max_angular_speed
        norm_pitch = np.clip(agent_pitch / 0.78, -1, 1)

        # 7. 最终拼接 (38维)
        return np.concatenate([
            [np.clip(dist_3d / 30.0, 0, 1)],
            [angle_to_goal_h / np.pi],
            [angle_to_goal_v / (np.pi / 2)],
            scan_ranges_32,
            [norm_v, norm_omega],
            [norm_pitch]
        ]).astype(np.float32)

    def _get_pitch(self):
        """获取小车的俯仰角"""
        if self.imu:
            # roll, pitch, yaw
            rpy = self.imu.getRollPitchYaw()
            return rpy[1]  # Webots 中通常 index 1 是 pitch
        return 0.0

    def step(self, action):
        # 1. 动作转换与电机控制 (保持不变)
        target_v = ((action[0] + 1.0) / 2.0) * self.max_linear_speed
        target_omega = action[1] * self.max_angular_speed

        # 差速模型
        v_l = float((target_v - target_omega * self.wheel_base / 2.0) / self.wheel_radius)
        v_r = float((target_v + target_omega * self.wheel_base / 2.0) / self.wheel_radius)
        for i, v in enumerate([v_l, v_r, v_l, v_r]):
            self.motors[i].setVelocity(v)

        # Webots 步进 (保持 4 个步进以获得稳定的物理反馈)
        for _ in range(4):
            if self.robot.step(self.timestep) == -1: break
        self.current_v, self.current_omega = target_v, target_omega

        # 2. 获取位置和姿态
        agent_pos, agent_theta = self._get_real_pose()
        # agent_pitch = self._get_pitch()
        # 获取 IMU 数据 (假设你已经在 __init__ 拿到了 self.imu 句柄)
        # Webots 的 getRollPitchYaw 返回 [roll, pitch, yaw]
        # 安全获取 IMU 数据
        if self.imu:
            rpy = self.imu.getRollPitchYaw()
            roll, pitch = rpy[0], rpy[1]
        else:
            roll, pitch = 0.0, 0.0

        # 计算距离 (成功判定用 2D，奖励计算用 3D)
        dist_2d = np.linalg.norm(agent_pos[[0, 2]] - self.goal_pos[[0, 2]])
        dist_3d = np.linalg.norm(agent_pos - self.goal_pos)

        # --- 深度数据空间分层处理 ---
        # getRangeImageArray 返回的是 [width][height] 的列表，转置后变为 (90, 160)
        # 这样索引就是 [行(高度), 列(宽度)]
        raw_range_2d = np.array(self.rangefinder.getRangeImageArray()).T

        # 碰撞判定危险区：只看视野的上半部分 (0 到 60 行)
        # 60 行以下的数据（60-90行）通常是脚下的地面，我们要忽略它
        collision_zone = raw_range_2d[0:60, :]
        min_dist_collision = np.min(collision_zone)

        # 用于压力场的距离（可以稍微宽泛一点，包含中下部视野，但不包含最底部的几行）
        pressure_zone = raw_range_2d[0:75, :]
        min_dist_pressure = np.min(pressure_zone)

        # 记录当前动作的转向方向：1 为左，-1 为右，0 为直行（防兜圈）
        current_dir = np.sign(target_omega) if abs(target_omega) > 0.1 else 0
        self.direction_history.append(current_dir)
        if len(self.direction_history) > 60:  # 只保留最近 1 秒左右的数据
            self.direction_history.pop(0)

        terminated = False

        # --- 优先级 1：终点判定 (2D) ---
        if dist_2d < 0.8:
            print("Goal Reached!")
            return self._get_obs(), 400.0, True, False, {}

        # --- 优先级 2：死亡判定 (注意这里的碰撞逻辑变化) ---
        # 边界检查
        out_of_bounds = np.any(np.abs(agent_pos[[0, 2]]) > 12.2)
        # 传感器碰撞 (只看上半视野)
        collision = min_dist_collision < 0.25
        # 翻车 (1.22 rad ≈ 70度)
        flipped = abs(roll) > 1.22 or abs(pitch) > 1.22
        # 静止超时（卡死）判定
        is_stuck = False
        # 如果线速度很小但角速度很大，说明在原地转圈
        spinning_too_much = (target_v < 0.05 and abs(target_omega) > 0.5)

        if self.prev_agent_pos is not None:
            movement = np.linalg.norm(agent_pos - self.prev_agent_pos)
            if movement < 0.01 or spinning_too_much:
                self.stuck_steps += 1
            else:
                # 采用“缓慢衰减”策略，比直接归零更能对付“走一步停两秒”的滑头模型
                self.stuck_steps = max(0, self.stuck_steps - 5)

            if self.stuck_steps >= 80:  # 稍微放宽到 150 步
                is_stuck = True
                print("Spinning or Stuck Detected! Resetting...")



        # 更新上一次的位置，供下一步使用
        self.prev_agent_pos = agent_pos.copy()

        # 只要满足 边界、碰撞、翻车 或 卡死 任意一个，就重置环境
        if out_of_bounds or collision or flipped or is_stuck:
            if flipped:
                print(f"Flipped Over! (Pitch/Roll exceeded 70 deg)")
                reward = -100.0
            elif is_stuck:
                cause = "Spinning" if spinning_too_much else "Stuck"
                print(f">>> {cause} Detected! (Steps: {self.stuck_steps})")
                reward = -30.0
            elif collision:
                print(f"Hit Obstacle! (Dist: {min_dist_collision:.2f}m)")
                reward = -50.0
            else:
                print("Out of Bounds!")
                reward = -50.0

            # 记得在返回前重置计数器，防止影响下一次 Episode
            self.stuck_steps = 0
            self.prev_agent_pos = None

            return self._get_obs(), float(reward), True, False, {}

        # --- 优先级 3：过程奖励 (Reward Shaping) ---
        # 0. 时间惩罚
        reward = -0.01
        # 1. 3D 距离增量奖
        # dist_reward = (self.prev_dist_3d - dist_3d) * 15.0
        # reward += dist_reward   #用 +=，把距离奖加到基础的时间惩罚上
        max_range = 35.0
        # 计算归一化距离比，用 clip 保证在 [0, 1] 之间，防止意外
        dist_ratio = np.clip(dist_3d / max_range, 0.0, 1.0)
        # 潜力奖：离得越近，分越高（最高 1.5，最低 0）
        potential_reward = (1.0 - dist_ratio) * 0.5
        reward += potential_reward

        self.prev_dist_3d = dist_3d

        # 2. 航向引导奖
        target_angle = np.arctan2(self.goal_pos[2] - agent_pos[2], self.goal_pos[0] - agent_pos[0])
        # 这里的 _normalize_angle 已经改成了返回弧度
        angle_diff_rad = self._normalize_angle(target_angle - agent_theta)

        if target_v > 0.3:  # 提高门槛，只有冲起来才给高分
            reward += 1.5 * (1.0 - abs(angle_diff_rad) / np.pi) * (target_v / self.max_linear_speed)
        elif target_v < 0.15:
            reward -= 0.1  # 龟速行驶也要扣钱，除非你在终点门口
        # 3. 姿态稳定性惩罚 (由于 4 米落差，这个很重要)
        # 惩罚绝对值，鼓励寻找平坦路径
        if abs(pitch) > 0.35:#坡度超过 20度 (约 0.35 rad) 时才开始惩罚
            reward -= (abs(pitch) - 0.35) * 0.1

        # 4. 近场磁铁奖与非线性压力场
        if dist_3d < 3.0:
            reward += 5.0 * (3.0 - dist_3d)

        #5.使用压力场区域的最小值进行避障惩罚
        if min_dist_pressure < 0.4:
            reward -= 1.0 * (0.4 - min_dist_pressure) ** 2

        #6. 严厉打击不必要的剧烈转向
        reward -= 0.5 * (abs(target_omega) / self.max_angular_speed)

        # 计算方向的一致性：如果 60 步里有 50 步都在往同一个方向转
        if len(self.direction_history) >= 60:
            sum_dir = sum(self.direction_history)
            if abs(sum_dir) > 45:  # 严重倾向于单向转圈
                reward -= 0.5  # 给一个很重的惩罚，让它觉得转圈“极度烧钱”

        if self.robot.getTime() % 0.5 < 0.05:
            # angle_to_goal_h 是弧度，我们转成角度 (degree) 更直观
            deg = np.degrees(angle_diff_rad)
            print(f"DEBUG -> 距离: {dist_3d:.2f}m | 水平夹角: {deg:.1f}° | 线速度: {target_v:.2f}")

        return self._get_obs(), float(reward), False, False, {}

    # --- 修改 _normalize_angle 函数 ---
    def _normalize_angle(self, angle):
        """将角度映射到 [-pi, pi]"""
        while angle > np.pi: angle -= 2 * np.pi
        while angle < -np.pi: angle += 2 * np.pi
        return angle  # 去掉这里的 / np.pi

    def reset(self, seed=None, options=None):
        # 这里的 super().reset 会处理 self.np_random 的初始化
        super().reset(seed=seed)

        self.stuck_steps = 0
        self.prev_agent_pos = None

        # 初始化重置计数器（如果不存在）
        if not hasattr(self, 'reset_counter'):
            self.reset_counter = 0

        # 只有在第一轮，或者每隔 20 轮时，才真正重置地形和树木
        # 这样可以节省大量等待物理沉降的 step 时间
        should_heavy_reset = (self.reset_counter % 20 == 0)
        self.reset_counter += 1

        if should_heavy_reset:
            # 1. 动态变换地形：每 20 轮换一个坑洼布局
            new_seed = self.np_random.integers(0, 9999)
            self.seed_field.setSFInt32(int(new_seed))

            # 2. 随机移动 11 棵树并“物理沉降”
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

            # 5. 随机放置目标点 (Goal)
            # 注意：如果你的目标点也是 Solid，记得也要给它设置高度或物理沉降
            gx = self.np_random.uniform(-11, 11)
            gz = self.np_random.uniform(-11, 11)
            # 确保目标点不要刷在树中间或者离小车太近
            self.goal_pos = np.array([gx, 4.0, gz])
            # 如果目标点节点存在，更新它的位置（这里假设你有 goal_node）
            if hasattr(self, 'goal_node') and self.goal_node:
                self.goal_node.getField("translation").setSFVec3f([gx, 4.0, gz])


        # --- 以下是每一轮 Episode 都要执行的轻量重置 ---

        # 4. 重置小车位置
        # 即使地形没变，小车的起点也可以稍微加一点随机扰动，增加泛化性
        start_x = self.np_random.uniform(-0.5, 0.5)
        start_z = self.np_random.uniform(-0.5, 0.5)
        self.trans_field.setSFVec3f([start_x, 0.3, start_z])
        self.robot_node.resetPhysics()
        # 在 reset 函数里重置位置后加入：
        self.trans_field.setSFVec3f([start_x, 0.5, start_z])  # 你原来的代码
        self.rot_field.setSFRotation([0, 1, 0, 0])  # 强制车体水平（0,1,0 是轴，0是弧度）
        # 核心：彻底切断动量
        self.robot_node.resetPhysics()
        self.robot_node.setVelocity([0, 0, 0, 0, 0, 0])  # [vx, vy, vz, wx, wy, wz] 全部清零
        #手动把所有电机速度归零
        for motor in self.motors:
            motor.setVelocity(0.0)
        self.current_v = 0.0
        self.current_omega = 0.0



        # --- 在 reset 函数最末尾修改 ---
        agent_pos, _ = self._get_real_pose()
        # 计算初始的 3D 欧氏距离
        self.prev_dist_3d = np.linalg.norm(agent_pos - self.goal_pos)

        return self._get_obs(), {}

