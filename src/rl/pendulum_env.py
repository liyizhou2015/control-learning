"""
Pendulum Gymnasium Environment for RL Training
将倒立摆包装为 Gymnasium 环境
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Any
import sys
import os

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.inverted_pendulum import InvertedPendulum


class PendulumEnv(gym.Env):
    """
    倒立摆 Gymnasium 环境
    
    状态空间: [x, x_dot, theta, theta_dot]
        - x: 小车位置 (m)
        - x_dot: 小车速度 (m/s)
        - theta: 摆角 (rad), 0 = 竖直向上
        - theta_dot: 摆角速度 (rad/s)
    
    动作空间: 连续控制力 u (N)
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        M: float = 1.0,      # 小车质量
        m: float = 0.1,      # 摆杆质量
        l: float = 0.5,      # 摆杆长度
        g: float = 9.81,     # 重力加速度
        dt: float = 0.01,    # 采样时间
        max_force: float = 20.0,  # 最大控制力
        max_steps: int = 1000,    # 最大步数
        render_mode: Optional[str] = None
    ):
        super().__init__()
        
        # 物理参数
        self.M = M
        self.m = m
        self.l = l
        self.g = g
        self.dt = dt
        self.max_force = max_force
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # 创建倒立摆模型
        self.pendulum = InvertedPendulum(M=M, m=m, l=l, g=g, dt=dt)
        
        # 动作空间: 连续控制力 [-max_force, max_force]
        self.action_space = spaces.Box(
            low=-max_force,
            high=max_force,
            shape=(1,),
            dtype=np.float32
        )
        
        # 状态空间: [x, x_dot, theta, theta_dot]
        # 设置合理的范围用于观察
        max_x = 5.0          # 最大位置
        max_x_dot = 10.0     # 最大速度
        max_theta = np.pi    # 最大角度
        max_theta_dot = 10.0 # 最大角速度
        
        self.observation_space = spaces.Box(
            low=np.array([-max_x, -max_x_dot, -max_theta, -max_theta_dot], dtype=np.float32),
            high=np.array([max_x, max_x_dot, max_theta, max_theta_dot], dtype=np.float32),
            dtype=np.float32
        )
        
        # 内部状态
        self.current_step = 0
        self.state = None
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """重置环境"""
        super().reset(seed=seed)
        
        # 随机初始状态（接近平衡位置）
        if options is not None and 'initial_state' in options:
            initial_state = np.array(options['initial_state'])
        else:
            # 随机初始化，角度在 [-0.1, 0.1] rad 范围内
            initial_state = np.array([
                self.np_random.uniform(-0.5, 0.5),   # x
                0.0,                                  # x_dot
                self.np_random.uniform(-0.1, 0.1),   # theta
                0.0                                   # theta_dot
            ])
        
        self.pendulum.reset(initial_state)
        self.state = self.pendulum.get_state()
        self.current_step = 0
        
        return self.state.astype(np.float32), {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        执行一步仿真
        
        Args:
            action: 控制输入 [force]
        
        Returns:
            observation: 新状态
            reward: 奖励
            terminated: 是否终止（失败）
            truncated: 是否截断（超时）
            info: 额外信息
        """
        # 确保动作在范围内
        force = np.clip(action, -self.max_force, self.max_force)[0]
        
        # 前进一步
        self.pendulum.step(force)
        self.state = self.pendulum.get_state()
        self.current_step += 1
        
        # 解包状态
        x, x_dot, theta, theta_dot = self.state
        
        # 计算奖励（基于 LQR 代价的负值）
        # 奖励 = -(Qx^2 + Q_theta*theta^2 + R*u^2)
        Q_x = 1.0
        Q_theta = 10.0
        Q_x_dot = 0.1
        Q_theta_dot = 0.1
        R = 0.01
        
        reward = -(
            Q_x * x**2 +
            Q_theta * theta**2 +
            Q_x_dot * x_dot**2 +
            Q_theta_dot * theta_dot**2 +
            R * force**2
        )
        
        # 终止条件：摆角超过 45 度或位置超出范围
        terminated = bool(
            abs(theta) > np.pi / 4 or  # 摆角 > 45度
            abs(x) > 3.0               # 位置超出 ±3m
        )
        
        # 截断条件：达到最大步数
        truncated = self.current_step >= self.max_steps
        
        info = {
            'force': force,
            'x': x,
            'theta': theta
        }
        
        return self.state.astype(np.float32), float(reward), terminated, truncated, info
    
    def render(self):
        """渲染（可选）"""
        if self.render_mode == "human":
            # 简单文本渲染
            x, x_dot, theta, theta_dot = self.state
            print(f"Step: {self.current_step}, x: {x:.3f}, theta: {theta:.3f} rad")
    
    def close(self):
        """关闭环境"""
        pass
    
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.state.copy()
