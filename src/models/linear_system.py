"""
Linear System Model
线性系统状态空间模型
"""

import numpy as np
from typing import Callable, Optional


class LinearSystem:
    """线性时不变系统: x_dot = Ax + Bu"""
    
    def __init__(self, A: np.ndarray, B: np.ndarray, 
                 C: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None,
                 x0: Optional[np.ndarray] = None, dt: float = 0.01):
        """
        初始化线性系统
        
        Args:
            A: 状态矩阵 (n x n)
            B: 输入矩阵 (n x m)
            C: 输出矩阵 (p x n)，默认单位阵
            D: 直接传递矩阵 (p x m)，默认零阵
            x0: 初始状态
            dt: 离散化时间步长
        """
        self.A = np.array(A)
        self.B = np.array(B)
        self.n = self.A.shape[0]  # 状态维度
        self.m = self.B.shape[1]  # 输入维度
        
        self.C = np.eye(self.n) if C is None else np.array(C)
        self.D = np.zeros((self.C.shape[0], self.m)) if D is None else np.array(D)
        
        self.x = np.zeros(self.n) if x0 is None else np.array(x0)
        self.dt = dt
        self.t = 0.0
        
    def reset(self, x0: Optional[np.ndarray] = None):
        """重置系统状态"""
        self.x = np.zeros(self.n) if x0 is None else np.array(x0)
        self.t = 0.0
        
    def step(self, u: np.ndarray) -> np.ndarray:
        """
        系统前进一步 (欧拉离散化)
        
        Args:
            u: 控制输入
            
        Returns:
            系统输出 y
        """
        u = np.array(u).reshape(-1)
        # x_dot = Ax + Bu
        x_dot = self.A @ self.x + self.B @ u
        self.x = self.x + x_dot * self.dt
        self.t += self.dt
        
        # y = Cx + Du
        y = self.C @ self.x + self.D @ u
        return y
    
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.x.copy()
    
    def get_output(self) -> np.ndarray:
        """获取当前输出"""
        return self.C @ self.x
