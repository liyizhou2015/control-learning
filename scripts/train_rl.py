"""
Train RL Controller for Pendulum
训练 PPO 策略
"""

import os
import sys
import numpy as np

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'rl'))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from pendulum_env import PendulumEnv


def train_ppo(
    total_timesteps: int = 100000,
    save_path: str = "models/ppo_pendulum",
    log_dir: str = "logs/ppo"
):
    """
    训练 PPO 控制器
    
    Args:
        total_timesteps: 总训练步数
        save_path: 模型保存路径
        log_dir: 日志目录
    """
    # 创建目录
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建环境
    env = PendulumEnv(dt=0.01, max_steps=1000)
    env = Monitor(env, log_dir)
    
    # 评估环境
    eval_env = PendulumEnv(dt=0.01, max_steps=1000)
    
    # 创建 PPO 模型
    # 使用默认参数，适合连续控制任务
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log=log_dir
    )
    
    # 评估回调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    print(f"开始训练 PPO，总步数: {total_timesteps}")
    print(f"模型保存路径: {save_path}")
    
    # 训练
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    # 保存最终模型
    final_path = os.path.join(save_path, "ppo_pendulum_final.zip")
    model.save(final_path)
    print(f"训练完成！模型已保存到: {final_path}")
    
    return model


def quick_train():
    """快速训练（用于测试）"""
    return train_ppo(total_timesteps=20000, save_path="models/ppo_pendulum_quick")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PPO for Pendulum")
    parser.add_argument("--quick", action="store_true", help="快速训练模式")
    parser.add_argument("--steps", type=int, default=100000, help="训练步数")
    
    args = parser.parse_args()
    
    if args.quick:
        print("快速训练模式（20k 步）...")
        train_ppo(total_timesteps=20000, save_path="models/ppo_pendulum_quick")
    else:
        print(f"完整训练模式（{args.steps} 步）...")
        train_ppo(total_timesteps=args.steps)
