"""
Simulation Utilities
仿真工具函数
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


def simulate_system(system, controller, reference, T: float, 
                    x0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    闭环系统仿真
    
    Args:
        system: 被控系统对象 (需有 step, reset, get_state 方法)
        controller: 控制器对象 (需有 compute_control, reset 方法)
        reference: 参考轨迹函数 reference(t) 或常数数组
        T: 仿真总时间
        x0: 初始状态
        
    Returns:
        t_array: 时间数组
        x_array: 状态轨迹
        u_array: 控制输入轨迹
    """
    dt = system.dt
    steps = int(T / dt)
    
    # 重置
    system.reset(x0)
    controller.reset()
    
    # 存储数组
    t_array = np.zeros(steps)
    x_array = np.zeros((steps, len(system.get_state())))
    u_array = np.zeros((steps, 1))  # 假设单输入
    
    for i in range(steps):
        t = i * dt
        t_array[i] = t
        
        # 获取参考值
        if callable(reference):
            ref = reference(t)
        else:
            ref = reference
            
        # 当前状态
        x = system.get_state()
        x_array[i] = x
        
        # 计算控制
        u = controller.compute_control(x, ref)
        u_array[i] = u
        
        # 系统前进一步
        system.step(u[0] if len(u) == 1 else u)
    
    return t_array, x_array, u_array


def plot_results(t: np.ndarray, x: np.ndarray, u: np.ndarray, 
                 labels: Optional[List[str]] = None,
                 title: str = "Control System Response"):
    """
    绘制仿真结果
    
    Args:
        t: 时间数组
        x: 状态轨迹 (n_steps x n_states)
        u: 控制输入轨迹
        labels: 状态变量标签
        title: 图表标题
    """
    n_states = x.shape[1]
    labels = labels or [f"x{i}" for i in range(n_states)]
    
    fig, axes = plt.subplots(n_states + 1, 1, figsize=(10, 3*(n_states+1)), sharex=True)
    
    # 绘制状态
    for i in range(n_states):
        axes[i].plot(t, x[:, i], label=labels[i])
        axes[i].set_ylabel(labels[i])
        axes[i].legend()
        axes[i].grid(True)
    
    # 绘制控制输入
    axes[-1].plot(t, u, label='u', color='red')
    axes[-1].set_ylabel('Control u')
    axes[-1].set_xlabel('Time (s)')
    axes[-1].legend()
    axes[-1].grid(True)
    
    fig.suptitle(title)
    plt.tight_layout()
    return fig
