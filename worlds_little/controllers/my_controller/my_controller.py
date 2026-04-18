from controller import Robot

# 创建机器人实例
robot = Robot()

# 获取仿真步长
timestep = int(robot.getBasicTimeStep())

# 初始化电机
motors = []
motor_names = ['front left wheel', 'front right wheel', 'back left wheel', 'back right wheel']

for name in motor_names:
    motor = robot.getDevice(name)
    motor.setPosition(float('inf'))  # 切换到速度控制模式
    motor.setVelocity(0.0)
    motors.append(motor)

MAX_SPEED = 6.4

# 主循环
while robot.step(timestep) != -1:
    # 动作逻辑：原地右转测试
    left_speed = 0.5 * MAX_SPEED
    right_speed = 0.5 * MAX_SPEED

    # 设置电机速度
    motors[0].setVelocity(left_speed)  # 左前
    motors[1].setVelocity(right_speed)  # 右前
    motors[2].setVelocity(left_speed)  # 左后
    motors[3].setVelocity(right_speed)  # 右后

    print(f"Current Speeds: Left={left_speed}, Right={right_speed}")