"""
Test LQR Controller
测试 LQR 控制器
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from src.controllers import LQRController
from src.models import InvertedPendulum
from src.utils import simulate_system, plot_results


def test_lqr_pendulum():
    """测试倒立摆的 LQR 控制"""
    print("=" * 50)
    print("Test: LQR Controller on Inverted Pendulum")
    print("=" * 50)
    
    dt = 0.01
    T = 5.0
    
    # 创建倒立摆并线性化
    pendulum = InvertedPendulum(dt=dt)
    A, B = pendulum.linearize()
    
    print(f"A matrix shape: {A.shape}")
    print(f"B matrix shape: {B.shape}")
    print("A =\n", A)
    print("B =\n", B)
    
    # LQR 权重矩阵
    # 状态: [x, x_dot, theta, theta_dot]
    # 惩罚: 位置偏差、角度偏差
    Q = np.diag([10.0, 1.0, 50.0, 5.0])  # 重视位置和角度
    R = np.array([[0.1]])  # 控制输入惩罚
    
    # 创建 LQR 控制器
    controller = LQRController(A, B, Q, R, dt=dt, continuous=True)
    
    K = controller.get_gain()
    print(f"\nLQR Gain K: {K.flatten()}")
    
    # 检查闭环极点
    A_cl = A - B @ K
    eigenvalues = np.linalg.eigvals(A_cl)
    print(f"Closed-loop eigenvalues: {eigenvalues}")
    print(f"All stable: {all(np.real(eigenvalues) < 0)}")
    
    # 使用线性化系统测试
    linear_system = pendulum.get_linear_system(dt=dt)
    linear_system.reset(np.array([0.1, 0, 0.2, 0]))  # 初始扰动
    controller.reset()
    
    # 目标: 原点
    reference = np.zeros(4)
    
    # 仿真
    t, x, u = simulate_system(linear_system, controller, reference, T)
    
    print(f"\nSimulation completed: {len(t)} steps")
    print(f"Final state: x={x[-1, 0]:.4f}, v={x[-1, 1]:.4f}, "
          f"theta={x[-1, 2]:.4f}, w={x[-1, 3]:.4f}")
    
    # 绘制
    fig = plot_results(t, x, u, 
                       labels=['Cart Pos', 'Cart Vel', 'Angle', 'Ang Vel'],
                       title='LQR Control of Linearized Inverted Pendulum')
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'experiments')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'lqr_pendulum_linear.png'), dpi=150)
    print(f"Plot saved to experiments/lqr_pendulum_linear.png")
    
    return True


def test_lqr_on_nonlinear_pendulum():
    """在非线性倒立摆上测试 LQR"""
    print("\n" + "=" * 50)
    print("Test: LQR on Nonlinear Inverted Pendulum")
    print("=" * 50)
    
    dt = 0.01
    T = 5.0
    
    pendulum = InvertedPendulum(dt=dt)
    A, B = pendulum.linearize()
    
    Q = np.diag([1.0, 0.1, 10.0, 0.1])  # 更保守的权重
    R = np.array([[1.0]])  # 更强的控制惩罚
    
    controller = LQRController(A, B, Q, R, dt=dt, continuous=True)
    
    # 手动仿真非线性系统
    steps = int(T / dt)
    t_array = np.zeros(steps)
    x_array = np.zeros((steps, 4))
    u_array = np.zeros((steps, 1))
    
    pendulum.reset(np.array([0.05, 0, 0.05, 0]))  # 更小的初始扰动
    controller.reset()
    reference = np.zeros(4)
    
    for i in range(steps):
        t = i * dt
        t_array[i] = t
        
        state = pendulum.get_state()
        x_array[i] = state
        
        u = controller.compute_control(state, reference)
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
    
    axes[4].plot(t_array, u_array, color='red')
    axes[4].set_ylabel('Force (N)')
    axes[4].set_xlabel('Time (s)')
    axes[4].grid(True)
    
    fig.suptitle('LQR Control of Nonlinear Inverted Pendulum')
    plt.tight_layout()
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'experiments')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'lqr_pendulum_nonlinear.png'), dpi=150)
    print(f"Plot saved to experiments/lqr_pendulum_nonlinear.png")
    
    return True


if __name__ == '__main__':
    test_lqr_pendulum()
    test_lqr_on_nonlinear_pendulum()
    
    print("\n" + "=" * 50)
    print("All LQR tests completed!")
    print("=" * 50)
