"""
Inverted Pendulum Model
倒立摆系统模型
"""

import numpy as np
from .linear_system import LinearSystem


class InvertedPendulum:
    """倒立摆系统 (非线性模型 + 线性化)"""
    
    def __init__(self, M: float = 1.0, m: float = 0.1, 
                 l: float = 0.5, g: float = 9.81, 
                 dt: float = 0.01):
        """
        初始化倒立摆
        
        Args:
            M: 小车质量 (kg)
            m: 摆杆质量 (kg)
            l: 摆杆长度 (m)
            g: 重力加速度 (m/s^2)
            dt: 采样时间
        """
        self.M = M
        self.m = m
        self.l = l
        self.g = g
        self.dt = dt
        
        # 状态: [x, x_dot, theta, theta_dot]
        # x: 小车位置, theta: 摆角 (0 = 竖直向上)
        self.x = np.zeros(4)
        self.t = 0.0
        
    def reset(self, x0: np.ndarray = None):
        """重置状态"""
        self.x = np.zeros(4) if x0 is None else np.array(x0)
        self.t = 0.0
        
    def dynamics(self, state: np.ndarray, u: float) -> np.ndarray:
        """
        非线性动力学方程
        
        Args:
            state: [x, x_dot, theta, theta_dot]
            u: 小车控制力
            
        Returns:
            状态导数 [x_dot, x_ddot, theta_dot, theta_ddot]
        """
        x, x_dot, theta, theta_dot = state
        
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        
        # 分母
        denom = self.M + self.m * sin_theta**2
        
        # 小车加速度
        x_ddot = (u + self.m * sin_theta * (self.l * theta_dot**2 + self.g * cos_theta)) / denom
        
        # 摆角加速度
        theta_ddot = (-u * cos_theta - self.m * self.l * theta_dot**2 * sin_theta * cos_theta 
                      - (self.M + self.m) * self.g * sin_theta) / (self.l * denom)
        
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])
    
    def step(self, u: float) -> np.ndarray:
        """
        前进一步 (欧拉积分)
        
        Args:
            u: 控制输入
            
        Returns:
            当前状态
        """
        x_dot = self.dynamics(self.x, u)
        self.x = self.x + x_dot * self.dt
        self.t += self.dt
        return self.x.copy()
    
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.x.copy()
    
    def linearize(self, theta_eq: float = 0.0) -> tuple:
        """
        在平衡点线性化，返回 (A, B) 矩阵
        
        Args:
            theta_eq: 平衡角度 (默认 0 = 竖直向上)
            
        Returns:
            A: 状态矩阵 (4x4)
            B: 输入矩阵 (4x1)
        """
        # 在 theta = 0 附近线性化
        # 状态: [x, x_dot, theta, theta_dot]
        
        M, m, l, g = self.M, self.m, self.l, self.g
        
        A = np.array([
            [0, 1, 0, 0],
            [0, 0, -m*g/M, 0],
            [0, 0, 0, 1],
            [0, 0, (M+m)*g/(M*l), 0]
        ])
        
        B = np.array([
            [0],
            [1/M],
            [0],
            [-1/(M*l)]
        ])
        
        return A, B
    
    def get_linear_system(self, dt: float = None) -> LinearSystem:
        """获取线性化后的系统模型"""
        A, B = self.linearize()
        dt = dt if dt is not None else self.dt
        return LinearSystem(A, B, dt=dt)
