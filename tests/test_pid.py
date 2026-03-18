"""
Test PID Controller on Simple System
测试 PID 控制器
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from src.controllers import PIDController
from src.models import LinearSystem
from src.utils import simulate_system, plot_results


def test_pid_second_order():
    """测试二阶系统的 PID 控制"""
    print("=" * 50)
    print("Test: PID Controller on Second-Order System")
    print("=" * 50)
    
    # 二阶系统: 1/(s^2 + s + 1)  -> 状态空间
    # x_dot = Ax + Bu
    A = np.array([[0, 1], [-1, -1]])
    B = np.array([[0], [1]])
    
    dt = 0.01
    T = 10.0
    
    # 创建系统
    system = LinearSystem(A, B, dt=dt)
    
    # PID 参数
    Kp, Ki, Kd = 5.0, 2.0, 1.0
    controller = PIDController(Kp, Ki, Kd, dt=dt)
    
    # 参考值 (阶跃)
    reference = np.array([1.0, 0.0])  # 目标位置=1, 速度=0
    
    # 仿真
    t, x, u = simulate_system(system, controller, reference, T, x0=np.array([0, 0]))
    
    print(f"Simulation completed: {len(t)} steps")
    print(f"Final state: x={x[-1, 0]:.4f}, v={x[-1, 1]:.4f}")
    print(f"Final control: u={u[-1, 0]:.4f}")
    
    # 绘制结果
    fig = plot_results(t, x, u, labels=['Position', 'Velocity'], 
                       title='PID Control of Second-Order System')
    
    # 保存
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'experiments')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'pid_test.png'), dpi=150)
    print(f"Plot saved to experiments/pid_test.png")
    
    return True


def test_pid_pendulum():
    """测试倒立摆的 PID 控制 (仅位置控制)"""
    print("\n" + "=" * 50)
    print("Test: PID Controller on Cart Position (Pendulum)")
    print("=" * 50)
    
    from src.models import InvertedPendulum
    
    dt = 0.01
    T = 5.0
    
    # 创建倒立摆
    pendulum = InvertedPendulum(dt=dt)
    
    # 仅控制小车位置 (简化测试)
    Kp, Ki, Kd = 10.0, 0.5, 2.0
    controller = PIDController(Kp, Ki, Kd, dt=dt, output_limit=(-20, 20))
    
    # 目标位置
    target_position = 1.0
    
    # 手动仿真 (因为倒立摆是非线性的)
    steps = int(T / dt)
    t_array = np.zeros(steps)
    x_array = np.zeros((steps, 4))
    u_array = np.zeros((steps, 1))
    
    pendulum.reset(np.array([0, 0, 0.1, 0]))  # 初始小角度
    controller.reset()
    
    for i in range(steps):
        t = i * dt
        t_array[i] = t
        
        state = pendulum.get_state()
        x_array[i] = state
        
        # 仅反馈小车位置
        pos = state[0]
        u = controller.compute_control(np.array([pos]), np.array([target_position]))
        u_array[i] = u
        
        pendulum.step(u[0])
    
    print(f"Simulation completed: {steps} steps")
    print(f"Final position: {x_array[-1, 0]:.4f} m")
    print(f"Final angle: {np.degrees(x_array[-1, 2]):.2f} deg")
    
    # 绘制
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    labels = ['Cart Pos (m)', 'Cart Vel (m/s)', 'Angle (rad)', 'Ang Vel (rad/s)']
    
    for i in range(4):
        axes[i].plot(t_array, x_array[:, i])
        axes[i].set_ylabel(labels[i])
        axes[i].grid(True)
        if i == 0:
            axes[i].axhline(y=target_position, color='r', linestyle='--', label='target')
            axes[i].legend()
    
    axes[4].plot(t_array, u_array, color='red')
    axes[4].set_ylabel('Force (N)')
    axes[4].set_xlabel('Time (s)')
    axes[4].grid(True)
    
    fig.suptitle('PID Control of Cart Position (Pendulum System)')
    plt.tight_layout()
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'experiments')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'pid_pendulum_test.png'), dpi=150)
    print(f"Plot saved to experiments/pid_pendulum_test.png")
    
    return True


if __name__ == '__main__':
    test_pid_second_order()
    test_pid_pendulum()
    print("\n" + "=" * 50)
    print("All PID tests completed!")
    print("=" * 50)
