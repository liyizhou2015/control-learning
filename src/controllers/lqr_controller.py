"""
LQR Controller
线性二次调节器 (最优控制)
"""

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are
from .base_controller import BaseController


class LQRController(BaseController):
    """LQR 最优控制器"""
    
    def __init__(self, A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray,
                 dt: float = 0.01, continuous: bool = True):
        """
        初始化 LQR 控制器
        
        Args:
            A: 系统状态矩阵
            B: 系统输入矩阵
            Q: 状态权重矩阵
            R: 控制输入权重矩阵
            dt: 采样时间
            continuous: 连续时间系统标志
        """
        super().__init__(dt)
        self.A = np.array(A)
        self.B = np.array(B)
        self.Q = np.array(Q)
        self.R = np.array(R)
        self.continuous = continuous
        
        # 求解 Riccati 方程得到最优增益
        self.K = self._compute_gain()
        
    def _compute_gain(self) -> np.ndarray:
        """计算最优反馈增益 K"""
        if self.continuous:
            # 连续时间: A^T P + P A - P B R^{-1} B^T P + Q = 0
            P = solve_continuous_are(self.A, self.B, self.Q, self.R)
            K = np.linalg.inv(self.R) @ self.B.T @ P
        else:
            # 离散时间: A^T P A - P - A^T P B (R + B^T P B)^{-1} B^T P A + Q = 0
            P = solve_discrete_are(self.A, self.B, self.Q, self.R)
            K = np.linalg.inv(self.R + self.B.T @ P @ self.B) @ self.B.T @ P @ self.A
        return K
        
    def reset(self):
        """重置控制器"""
        self.t = 0.0
        
    def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        计算 LQR 控制: u = -K(x - x_ref)
        
        Args:
            state: 当前状态向量
            reference: 参考状态
            
        Returns:
            控制输出
        """
        error = state - reference
        u = -self.K @ error
        self.step()
        return u
    
    def get_gain(self) -> np.ndarray:
        """获取反馈增益矩阵"""
        return self.K.copy()
