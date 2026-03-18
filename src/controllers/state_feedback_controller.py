"""
State Feedback Controller
状态反馈控制器 (极点配置)
"""

import numpy as np
from scipy.linalg import solve_continuous_are, eig
from .base_controller import BaseController


class StateFeedbackController(BaseController):
    """状态反馈控制器"""
    
    def __init__(self, K: np.ndarray, dt: float = 0.01):
        """
        初始化状态反馈控制器
        
        Args:
            K: 反馈增益矩阵
            dt: 采样时间
        """
        super().__init__(dt)
        self.K = np.array(K)
        
    def reset(self):
        """重置控制器"""
        self.t = 0.0
        
    def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        计算状态反馈控制: u = -K(x - x_ref)
        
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
    
    @staticmethod
    def place_poles(A: np.ndarray, B: np.ndarray, poles: np.ndarray) -> np.ndarray:
        """
        极点配置设计反馈增益 K
        
        Args:
            A: 系统状态矩阵
            B: 系统输入矩阵
            poles: 期望极点位置
            
        Returns:
            反馈增益矩阵 K
        """
        from scipy.signal import place_poles
        result = place_poles(A, B, poles)
        return result.gain_matrix
