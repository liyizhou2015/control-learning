"""
PID Controller
比例-积分-微分控制器实现
"""

import numpy as np
from .base_controller import BaseController


class PIDController(BaseController):
    """PID 控制器"""
    
    def __init__(self, Kp: float, Ki: float = 0.0, Kd: float = 0.0, 
                 dt: float = 0.01, output_limit: tuple = None):
        """
        初始化 PID 控制器
        
        Args:
            Kp: 比例增益
            Ki: 积分增益
            Kd: 微分增益
            dt: 采样时间
            output_limit: 输出限制 (min, max)
        """
        super().__init__(dt)
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.output_limit = output_limit
        
        # 状态变量
        self.integral = 0.0
        self.prev_error = 0.0
        
    def reset(self):
        """重置控制器状态"""
        self.integral = 0.0
        self.prev_error = 0.0
        self.t = 0.0
        
    def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        计算 PID 控制输出
        
        Args:
            state: 当前状态 (标量或单元素数组)
            reference: 目标参考值
            
        Returns:
            控制输出
        """
        # 提取标量值 (取第一个元素)
        current = float(state.flat[0]) if isinstance(state, np.ndarray) else float(state)
        target = float(reference.flat[0]) if isinstance(reference, np.ndarray) else float(reference)
        
        # 计算误差
        error = target - current
        
        # 积分项
        self.integral += error * self.dt
        
        # 微分项
        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error
        
        # PID 输出
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        
        # 输出限幅
        if self.output_limit is not None:
            output = np.clip(output, self.output_limit[0], self.output_limit[1])
            
        self.step()
        return np.array([output])
