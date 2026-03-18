"""
Compare RL (PPO) vs LQR Controller
对比实验：强化学习 vs 最优控制
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'rl'))

from stable_baselines3 import PPO

from pendulum_env import PendulumEnv
from rl_controller import RLController
from controllers.lqr_controller import LQRController
from models.inverted_pendulum import InvertedPendulum


def run_lqr_simulation(pendulum, duration=5.0, dt=0.01):
    """运行 LQR 仿真"""
    # 线性化获取 A, B 矩阵
    A, B = pendulum.linearize()
    
    # LQR 权重（与 RL 奖励函数对应）
    Q = np.diag([1.0, 0.1, 10.0, 0.1])  # [x, x_dot, theta, theta_dot]
    R = np.array([[0.01]])
    
    # 创建 LQR 控制器
    controller = LQRController(A, B, Q, R, dt=dt, continuous=False)
    
    # 仿真
    steps = int(duration / dt)
    states = []
    controls = []
    times = []
    
    for i in range(steps):
        state = pendulum.get_state()
        reference = np.zeros(4)  # 调节到原点
        
        u = controller.compute_control(state, reference)
        pendulum.step(u[0])
        
        states.append(state.copy())
        controls.append(u[0])
        times.append(i * dt)
    
    return np.array(times), np.array(states), np.array(controls)


def run_rl_simulation(env, rl_controller, duration=5.0, dt=0.01):
    """运行 RL 仿真"""
    steps = int(duration / dt)
    states = []
    controls = []
    times = []
    
    # 重置环境
    state, _ = env.reset()
    rl_controller.reset()
    
    for i in range(steps):
        reference = np.zeros(4)
        u = rl_controller.compute_control(state, reference)
        
        state, reward, terminated, truncated, info = env.step(u)
        
        states.append(state.copy())
        controls.append(u[0] if len(u) > 0 else u)
        times.append(i * dt)
        
        if terminated or truncated:
            break
    
    return np.array(times), np.array(states), np.array(controls)


def plot_comparison(times_lqr, states_lqr, controls_lqr,
                    times_rl, states_rl, controls_rl,
                    save_path="experiments/rl_vs_lqr.png"):
    """绘制对比图"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # 位置对比
    axes[0].plot(times_lqr, states_lqr[:, 0], 'b-', label='LQR', linewidth=2)
    axes[0].plot(times_rl, states_rl[:, 0], 'r--', label='RL (PPO)', linewidth=2)
    axes[0].axhline(y=0, color='k', linestyle=':', alpha=0.5)
    axes[0].set_ylabel('Cart Position (m)')
    axes[0].set_title('RL vs LQR Controller Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 角度对比
    axes[1].plot(times_lqr, np.rad2deg(states_lqr[:, 2]), 'b-', label='LQR', linewidth=2)
    axes[1].plot(times_rl, np.rad2deg(states_rl[:, 2]), 'r--', label='RL (PPO)', linewidth=2)
    axes[1].axhline(y=0, color='k', linestyle=':', alpha=0.5)
    axes[1].set_ylabel('Pendulum Angle (deg)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 控制输入对比
    axes[2].plot(times_lqr, controls_lqr, 'b-', label='LQR', linewidth=2)
    axes[2].plot(times_rl, controls_rl, 'r--', label='RL (PPO)', linewidth=2)
    axes[2].axhline(y=0, color='k', linestyle=':', alpha=0.5)
    axes[2].set_ylabel('Control Force (N)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"对比图已保存: {save_path}")
    plt.close()


def compute_metrics(states, controls, dt):
    """计算性能指标"""
    # 累计误差
    position_error = np.sum(states[:, 0]**2) * dt
    angle_error = np.sum(states[:, 2]**2) * dt
    control_effort = np.sum(controls**2) * dt
    
    # 稳定时间（角度进入 ±5 度范围内）
    angle_deg = np.rad2deg(states[:, 2])
    stable_mask = np.abs(angle_deg) < 5
    settling_time = None
    for i in range(len(stable_mask) - 100):  # 持续 100 步
        if np.all(stable_mask[i:i+100]):
            settling_time = i * dt
            break
    
    return {
        'position_error': position_error,
        'angle_error': angle_error,
        'control_effort': control_effort,
        'settling_time': settling_time
    }


def compare_controllers(model_path="models/ppo_pendulum_quick/best_model.zip"):
    """
    对比 LQR 和 RL 控制器
    """
    print("=" * 60)
    print("RL (PPO) vs LQR Controller Comparison")
    print("=" * 60)
    
    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        print("请先运行训练: python scripts/train_rl.py --quick")
        return
    
    # 加载 RL 模型
    print(f"加载 RL 模型: {model_path}")
    rl_model = PPO.load(model_path)
    
    # 创建环境
    dt = 0.01
    duration = 5.0
    
    # 相同初始条件
    initial_state = np.array([0.5, 0.0, 0.1, 0.0])  # [x, x_dot, theta, theta_dot]
    
    # --- LQR 仿真 ---
    print("\n运行 LQR 仿真...")
    pendulum_lqr = InvertedPendulum(M=1.0, m=0.1, l=0.5, g=9.81, dt=dt)
    pendulum_lqr.reset(initial_state)
    
    times_lqr, states_lqr, controls_lqr = run_lqr_simulation(
        pendulum_lqr, duration=duration, dt=dt
    )
    
    # --- RL 仿真 ---
    print("运行 RL 仿真...")
    env = PendulumEnv(dt=dt, max_steps=int(duration/dt))
    rl_controller = RLController(rl_model, dt=dt)
    
    times_rl, states_rl, controls_rl = run_rl_simulation(
        env, rl_controller, duration=duration, dt=dt
    )
    
    # --- 计算指标 ---
    print("\n" + "=" * 60)
    print("Performance Metrics")
    print("=" * 60)
    
    metrics_lqr = compute_metrics(states_lqr, controls_lqr, dt)
    metrics_rl = compute_metrics(states_rl, controls_rl, dt)
    
    print(f"\n{'Metric':<25} {'LQR':>15} {'RL (PPO)':>15}")
    print("-" * 60)
    print(f"{'Position Error (m²·s)':<25} {metrics_lqr['position_error']:>15.4f} {metrics_rl['position_error']:>15.4f}")
    print(f"{'Angle Error (rad²·s)':<25} {metrics_lqr['angle_error']:>15.4f} {metrics_rl['angle_error']:>15.4f}")
    print(f"{'Control Effort (N²·s)':<25} {metrics_lqr['control_effort']:>15.4f} {metrics_rl['control_effort']:>15.4f}")
    
    lqr_settle = f"{metrics_lqr['settling_time']:.2f}s" if metrics_lqr['settling_time'] else "N/A"
    rl_settle = f"{metrics_rl['settling_time']:.2f}s" if metrics_rl['settling_time'] else "N/A"
    print(f"{'Settling Time':<25} {lqr_settle:>15} {rl_settle:>15}")
    
    # --- 绘制对比图 ---
    print("\n生成对比图...")
    os.makedirs("experiments", exist_ok=True)
    plot_comparison(
        times_lqr, states_lqr, controls_lqr,
        times_rl, states_rl, controls_rl,
        save_path="experiments/rl_vs_lqr.png"
    )
    
    print("\n对比完成！")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare RL vs LQR")
    parser.add_argument(
        "--model",
        type=str,
        default="models/ppo_pendulum_quick/best_model.zip",
        help="Path to trained RL model"
    )
    
    args = parser.parse_args()
    
    compare_controllers(model_path=args.model)
