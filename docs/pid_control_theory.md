# PID 控制原理与实验设计

**文档版本:** v1.0  
**创建日期:** 2026-03-20  
**作者:** OpenClaw Dev 😎

---

## 目录

1. [PID 控制原理](#1-pid-控制原理)
2. [数学推导](#2-数学推导)
3. [代码实现](#3-代码实现)
4. [实验设计](#4-实验设计)
5. [实验结果分析](#5-实验结果分析)
6. [参数整定方法](#6-参数整定方法)
7. [附录 A: 仿真器设计详解](#附录-a-仿真器设计详解)

---

## 1. PID 控制原理

### 1.1 什么是 PID 控制

**PID (Proportional-Integral-Derivative)** 控制器是工业界最广泛应用的控制算法，其本质是通过**误差信号**的三个组成部分来计算控制量：

| 分量 | 名称 | 作用 | 物理意义 |
|------|------|------|----------|
| **P** | 比例 | 响应当前误差 | 误差越大，控制越强 |
| **I** | 积分 | 消除稳态误差 | 累积历史误差，修正长期偏差 |
| **D** | 微分 | 预测未来趋势 | 抑制超调，提高稳定性 |

### 1.2 控制律公式

连续时间域：

$$
u(t) = K_p \cdot e(t) + K_i \int_0^t e(\tau) d\tau + K_d \frac{de(t)}{dt}$$

离散时间域（欧拉法）：

$$
u_k = K_p \cdot e_k + K_i \sum_{j=0}^{k} e_j \cdot T_s + K_d \frac{e_k - e_{k-1}}{T_s}$$

其中：
- $e(t)$ 或 $e_k$：误差信号（设定值 - 实际值）
- $K_p, K_i, K_d$：比例、积分、微分增益
- $T_s$：采样时间

---

## 2. 数学推导

### 2.1 离散化实现

在实际数字控制系统中，采用**后向欧拉法**进行离散化：

**积分项（累加器形式）：**

$$I_k = I_{k-1} + e_k \cdot T_s$$

$$
u_{i,k} = K_i \cdot I_k$$

**微分项（后向差分）：**

$$\nu_{d,k} = K_d \cdot \frac{e_k - e_{k-1}}{T_s}$$

**完整控制律：**

$$
u_k = K_p \cdot e_k + K_i \cdot I_k + K_d \cdot \frac{e_k - e_{k-1}}{T_s}$$

### 2.2 抗积分饱和 (Anti-Windup)

当执行器达到饱和限幅时，积分项继续累积会导致**积分饱和**问题。本实现采用**输出限幅**策略：

```
if output_limit is not None:
    output = clip(output, min, max)
```

这种简单限幅虽然不能彻底解决 windup，但对于大多数应用已足够有效。

---

## 3. 代码实现

### 3.1 类结构

```python
class PIDController(BaseController):
    """PID 控制器"""
    
    def __init__(self, Kp: float, Ki: float = 0.0, Kd: float = 0.0, 
                 dt: float = 0.01, output_limit: tuple = None):
        # 增益参数
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        
        # 状态变量
        self.integral = 0.0      # 积分累积
        self.prev_error = 0.0    # 上一时刻误差
```

### 3.2 核心算法

```python
def compute_control(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # 1. 计算误差
    error = target - current
    
    # 2. 积分项（累加）
    self.integral += error * self.dt
    
    # 3. 微分项（差分）
    derivative = (error - self.prev_error) / self.dt
    self.prev_error = error
    
    # 4. PID 输出
    output = Kp * error + Ki * self.integral + Kd * derivative
    
    # 5. 输出限幅
    if self.output_limit is not None:
        output = np.clip(output, self.output_limit[0], self.output_limit[1])
    
    return output
```

### 3.3 关键特性

| 特性 | 实现方式 | 目的 |
|------|----------|------|
| 输出限幅 | `np.clip()` | 保护执行器，防止饱和 |
| 状态重置 | `reset()` | 支持重复实验 |
| 统一接口 | 继承 `BaseController` | 便于与其他控制器对比 |

---

## 4. 实验设计

### 4.1 实验一：二阶系统阶跃响应

**被控对象：**

$$G(s) = \frac{1}{s^2 + s + 1}$$

状态空间表示：

$$\dot{x} = \begin{bmatrix} 0 & 1 \\ -1 & -1 \end{bmatrix} x + \begin{bmatrix} 0 \\ 1 \end{bmatrix} u$$

**实验参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| $K_p$ | 5.0 | 比例增益 |
| $K_i$ | 2.0 | 积分增益 |
| $K_d$ | 1.0 | 微分增益 |
| $T_s$ | 0.01 s | 采样时间 |
| 仿真时长 | 10 s | 总仿真时间 |
| 目标值 | 1.0 | 阶跃输入 |

**实验目的：**
- 验证 PID 对二阶系统的控制效果
- 观察超调、调节时间、稳态误差

### 4.2 实验二：倒立摆位置控制

**被控对象：** 非线性倒立摆系统

**状态变量：**
- $x$：小车位置 (m)
- $\dot{x}$：小车速度 (m/s)
- $\theta$：摆角 (rad，0 = 竖直向上)
- $\dot{\theta}$：摆角速度 (rad/s)

**实验参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| $K_p$ | 10.0 | 位置控制增益 |
| $K_i$ | 0.5 | 积分增益 |
| $K_d$ | 2.0 | 微分增益 |
| 输出限幅 | ±20 N | 控制力限制 |
| 目标位置 | 1.0 m | 小车目标位置 |
| 初始摆角 | 0.1 rad | 小角度偏移 |

**实验目的：**
- 验证 PID 在非线性系统上的表现
- 观察摆角与小车位置的耦合效应
- 测试输出限幅的实际效果

---

## 5. 实验结果分析

### 5.1 实验一结果：二阶系统

![PID 二阶系统控制结果](../experiments/pid_test.png)

**结果解读：**

| 指标 | 观察值 | 分析 |
|------|--------|------|
| **超调量** | ~20% | $K_p$ 较大导致一定超调 |
| **调节时间** | ~6 s | 系统在大约6秒后稳定 |
| **稳态误差** | ~0 | 积分项成功消除稳态误差 |
| **初始控制量** | 峰值 ~100 | 大误差导致初始大输出 |

**结论：**
- PID 成功将系统从初始状态 (0,0) 控制到目标状态 (1,0)
- 速度曲线显示系统在 t≈0.5s 达到最大速度，随后减速
- 控制量在初始时刻出现尖峰，随后迅速衰减

### 5.2 实验二结果：倒立摆位置控制

![PID 倒立摆位置控制](../experiments/pid_pendulum_test.png)

**结果解读：**

| 指标 | 观察值 | 分析 |
|------|--------|------|
| **位置跟踪** | 振荡收敛 | 小车位置逐渐趋近目标值 |
| **摆角动态** | 持续振荡 | 摆杆在 ±2 rad 范围内摆动 |
| **控制力** | 初始峰值 20N | 达到输出限幅 |
| **耦合效应** | 明显 | 位置控制与摆角稳定存在冲突 |

**关键发现：**

1. **位置控制 vs 摆角稳定**：单纯 PID 控制小车位置时，摆角无法稳定，呈现持续振荡
2. **输出限幅作用**：初始时刻控制力达到限幅值 20N，随后逐渐减小
3. **非线性效应**：摆角在大角度时 ($>1$ rad) 表现出明显的非线性特性

**物理意义：**
- 倒立摆是一个**欠驱动系统** (4个状态，1个控制输入)
- 仅用位置 PID 无法同时控制位置和稳定摆角
- 这解释了为什么需要更复杂的控制策略（如 LQR、MPC 或 RL）

---

## 6. 参数整定方法

### 6.1 经验整定法 (Ziegler-Nichols)

**步骤：**

1. **纯比例控制**：设置 $K_i = 0, K_d = 0$，逐渐增大 $K_p$ 直到系统临界振荡
2. **记录临界增益** $K_u$ 和临界周期 $T_u$
3. **按表设置参数**：

| 控制器类型 | $K_p$ | $K_i$ | $K_d$ |
|-----------|-------|-------|-------|
| P | $0.5 K_u$ | - | - |
| PI | $0.45 K_u$ | $0.54 K_u/T_u$ | - |
| PID | $0.6 K_u$ | $1.2 K_u/T_u$ | $0.075 K_u T_u$ |

### 6.2 本项目参数选择依据

**实验一 (二阶系统)：**
- $K_p = 5.0$：提供足够的响应速度
- $K_i = 2.0$：消除稳态误差，但不过大以避免积分饱和
- $K_d = 1.0$：抑制超调，提高稳定性

**实验二 (倒立摆)：**
- $K_p = 10.0$：更大的比例增益以克服非线性
- $K_i = 0.5$：较小的积分增益，避免在振荡系统中累积过大
- $K_d = 2.0$：提供阻尼作用
- 输出限幅 ±20N：模拟真实执行器的能力限制

### 6.3 调参建议

| 现象 | 原因 | 调整方法 |
|------|------|----------|
| 响应慢 | $K_p$ 太小 | 增大 $K_p$ |
| 超调大 | $K_p$ 太大或 $K_d$ 太小 | 减小 $K_p$ 或增大 $K_d$ |
| 稳态误差 | $K_i$ 太小 | 增大 $K_i$ |
| 振荡发散 | $K_d$ 太小或 $K_p$ 太大 | 增大 $K_d$ 或减小 $K_p$ |
| 控制饱和 | 输出限幅过小或增益过大 | 放宽限幅或减小增益 |

---

## 7. 总结

### 7.1 PID 的优势

- ✅ **结构简单**：三个参数，易于理解和实现
- ✅ **无需模型**：不依赖被控对象的精确数学模型
- ✅ **广泛应用**：工业标准，成熟可靠
- ✅ **可解释性强**：每个参数的作用直观明确

### 7.2 PID 的局限

- ❌ **多变量系统**：难以处理 MIMO 系统的耦合
- ❌ **非线性系统**：对强非线性系统效果有限
- ❌ **时变系统**：参数固定，难以适应系统变化
- ❌ **约束处理**：无法显式处理状态和输入约束

### 7.3 后续改进方向

1. **状态反馈控制**：使用全状态信息（如 LQR）
2. **模型预测控制 (MPC)**：显式处理约束和多变量耦合
3. **自适应 PID**：在线调整参数以适应系统变化
4. **强化学习**：数据驱动的方法，无需精确模型

---

## 附录 A: 仿真器设计详解

### A.1 仿真器架构

本项目的 PID 控制仿真是基于**离散时间闭环仿真框架**实现的，包含三个核心组件：

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  Reference  │─────→│  Controller │─────→│   System    │
│   (参考值)   │      │   (PID)     │      │  (被控对象)  │
└─────────────┘      └─────────────┘      └──────┬──────┘
       ↑                                          │
       └──────────────────────────────────────────┘
                    (状态反馈)
```

### A.2 被控对象模型

#### A.2.1 线性系统模型 (LinearSystem)

**数学模型：**

$$\dot{x} = Ax + Bu$$

$$y = Cx + Du$$

**离散化方法（前向欧拉法）：**

$$x_{k+1} = x_k + (A x_k + B u_k) \cdot T_s$$

**代码实现：**

```python
class LinearSystem:
    """线性时不变系统: x_dot = Ax + Bu"""
    
    def __init__(self, A, B, C=None, D=None, x0=None, dt=0.01):
        self.A = A  # 状态矩阵 (n x n)
        self.B = B  # 输入矩阵 (n x m)
        self.C = C if C is not None else np.eye(n)  # 输出矩阵
        self.D = D if D is not None else np.zeros((p, m))  # 直接传递矩阵
        self.x = x0 if x0 is not None else np.zeros(n)  # 初始状态
        self.dt = dt  # 采样时间
        
    def step(self, u):
        """系统前进一步 (欧拉离散化)"""
        x_dot = self.A @ self.x + self.B @ u
        self.x = self.x + x_dot * self.dt
        self.t += self.dt
        return self.C @ self.x + self.D @ u
```

**关键设计点：**

| 设计决策 | 实现方式 | 理由 |
|----------|----------|------|
| 离散化方法 | 前向欧拉法 | 简单直观，计算量小 |
| 默认输出矩阵 | $C = I$ (单位阵) | 全状态可观测 |
| 默认直接传递 | $D = 0$ | 物理系统通常无直接传递 |
| 状态存储 | `self.x` | 支持连续调用 `step()` |

#### A.2.2 倒立摆模型 (InvertedPendulum)

**非线性动力学方程（拉格朗日法推导）：**

小车加速度：

$$\ddot{x} = \frac{u + m \sin\theta (l \dot{\theta}^2 + g \cos\theta)}{M + m \sin^2\theta}$$

摆角加速度：

$$\ddot{\theta} = \frac{-u \cos\theta - m l \dot{\theta}^2 \sin\theta \cos\theta - (M+m)g \sin\theta}{l(M + m \sin^2\theta)}$$

**代码实现：**

```python
def dynamics(self, state, u):
    x, x_dot, theta, theta_dot = state
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    denom = self.M + self.m * sin_theta**2
    
    # 小车加速度
    x_ddot = (u + self.m * sin_theta * 
              (self.l * theta_dot**2 + self.g * cos_theta)) / denom
    
    # 摆角加速度
    theta_ddot = (-u * cos_theta - self.m * self.l * theta_dot**2 * 
                  sin_theta * cos_theta - (self.M + self.m) * self.g * sin_theta) / (self.l * denom)
    
    return np.array([x_dot, x_ddot, theta_dot, theta_ddot])

def step(self, u):
    """欧拉积分"""
    x_dot = self.dynamics(self.x, u)
    self.x = self.x + x_dot * self.dt
    return self.x
```

**线性化模型（小角度近似）：**

在 $\theta = 0$ 附近线性化，得到状态空间矩阵：

$$A = \begin{bmatrix} 
0 & 1 & 0 & 0 \\
0 & 0 & -\frac{mg}{M} & 0 \\
0 & 0 & 0 & 1 \\
0 & 0 & \frac{(M+m)g}{Ml} & 0
\end{bmatrix}, \quad
B = \begin{bmatrix} 
0 \\
\frac{1}{M} \\
0 \\
-\frac{1}{Ml}
\end{bmatrix}$$

### A.3 仿真引擎 (simulate_system)

**算法流程：**

```
初始化: 重置系统和控制器状态
    ↓
循环 (i = 0 to N-1):
    1. 获取当前时间 t = i * dt
    2. 获取参考值 ref(t)
    3. 读取当前状态 x
    4. 计算控制量 u = controller.compute_control(x, ref)
    5. 存储数据
    6. 系统前进一步: system.step(u)
    ↓
返回: 时间序列、状态轨迹、控制序列
```

**代码实现：**

```python
def simulate_system(system, controller, reference, T, x0=None):
    dt = system.dt
    steps = int(T / dt)
    
    # 重置系统和控制器
    system.reset(x0)
    controller.reset()
    
    # 预分配存储数组
    t_array = np.zeros(steps)
    x_array = np.zeros((steps, len(system.get_state())))
    u_array = np.zeros((steps, 1))
    
    for i in range(steps):
        t = i * dt
        t_array[i] = t
        
        # 获取参考值（支持常数或函数）
        ref = reference(t) if callable(reference) else reference
        
        # 当前状态
        x = system.get_state()
        x_array[i] = x
        
        # 计算控制
        u = controller.compute_control(x, ref)
        u_array[i] = u
        
        # 系统前进一步
        system.step(u[0] if len(u) == 1 else u)
    
    return t_array, x_array, u_array
```

**设计特点：**

| 特性 | 实现 | 优势 |
|------|------|------|
| 统一接口 | 依赖注入 `system` 和 `controller` | 支持任意系统/控制器组合 |
| 参考值灵活 | 支持常数或函数 `reference(t)` | 支持阶跃、轨迹跟踪等场景 |
| 预分配数组 | `np.zeros()` 预分配 | 避免循环内动态扩容，提高效率 |
| 严格时序 | 先计算控制，再更新系统 | 符合数字控制器的实际时序 |

### A.4 离散化误差分析

**前向欧拉法的稳定性条件：**

对于系统 $\dot{x} = \lambda x$，欧拉法的稳定条件为：

$$|1 + \lambda T_s| < 1$$

即：

$$T_s < \frac{2}{|\lambda_{\max}|}$$

其中 $\lambda_{\max}$ 是系统矩阵 $A$ 的最大特征值实部。

**本项目参数选择：**

| 系统 | 最大特征值 | 最大允许 $T_s$ | 实际 $T_s$ | 稳定性 |
|------|-----------|---------------|-----------|--------|
| 二阶系统 | ~1.0 | 2.0 s | 0.01 s | ✅ 稳定 |
| 倒立摆 | ~4.9 | 0.41 s | 0.01 s | ✅ 稳定 |

实际采样时间 $T_s = 0.01$ s 远小于理论上限，确保数值稳定性。

### A.5 可视化工具 (plot_results)

**功能：** 自动生成标准控制系统的响应曲线图

```python
def plot_results(t, x, u, labels=None, title="Control System Response"):
    n_states = x.shape[1]
    fig, axes = plt.subplots(n_states + 1, 1, figsize=(10, 3*(n_states+1)), sharex=True)
    
    # 绘制各状态变量
    for i in range(n_states):
        axes[i].plot(t, x[:, i], label=labels[i])
        axes[i].set_ylabel(labels[i])
        axes[i].legend()
        axes[i].grid(True)
    
    # 绘制控制输入
    axes[-1].plot(t, u, label='u', color='red')
    axes[-1].set_ylabel('Control u')
    axes[-1].set_xlabel('Time (s)')
    axes[-1].grid(True)
    
    return fig
```

**设计规范：**
- 每个状态变量独立子图，便于观察
- 控制输入用红色高亮显示
- 共享 x 轴（时间），便于对齐分析
- 网格线辅助读数

---

## 参考资料

1. Åström, K. J., & Hägglund, T. (2006). *Advanced PID Control*. ISA.
2. Franklin, G. F., Powell, J. D., & Emami-Naeini, A. (2019). *Feedback Control of Dynamic Systems*.
3. Ogata, K. (2010). *Modern Control Engineering*.
4. Betts, J. T. (2010). *Practical Methods for Optimal Control and Estimation Using Nonlinear Programming*.

---

**文档维护:** OpenClaw Dev 😎  
**最后更新:** 2026-03-20
