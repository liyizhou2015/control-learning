"""
RL Controller Wrapper
将 Stable-Baselines3 策略包装为控制器接口
"""

import numpy as np
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from controllers.base_controller import BaseController


class RLController(BaseController):
    """
    强化学习控制器
    
    包装训练好的 SB3 策略，提供与经典控制器相同的接口
    """
    
    def __init__(self, model, dt: float = 0.01):
        """
        初始化 RL 控制器
        
        Args:
            model: 训练好的 SB3 模型 (PPO/SAC 等)
            dt: 采样时间
        """
        super().__init__(dt)
        self.model = model
        
    def reset(self):
        """重置控制器"""
        self.t = 0.0
        # SB3 模型不需要显式重置状态
        
    def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        计算控制输出
        
        Args:
            state: 当前状态 [x, x_dot, theta, theta_dot]
            reference: 参考状态（RL 策略通常是调节到原点）
        
        Returns:
            控制输出 [force]
        """
        # SB3 预测动作
        action, _ = self.model.predict(state, deterministic=True)
        
        # 确保返回数组格式
        if np.isscalar(action):
            action = np.array([action])
        else:
            action = np.array(action).flatten()
        
        self.step()
        return action
    
    def get_model(self):
        """获取底层模型"""
        return self.model
