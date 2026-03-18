"""
Base Controller Interface
所有控制器的基类，定义统一接口
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseController(ABC):
    """控制器基类"""
    
    def __init__(self, dt: float = 0.01):
        """
        初始化控制器
        
        Args:
            dt: 采样时间 (秒)
        """
        self.dt = dt
        self.t = 0.0
        
    @abstractmethod
    def reset(self):
        """重置控制器状态"""
        pass
    
    @abstractmethod
    def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        计算控制输出
        
        Args:
            state: 当前状态向量
            reference: 参考状态/目标值
            
        Returns:
            控制输出向量
        """
        pass
    
    def step(self):
        """时间步进"""
        self.t += self.dt
