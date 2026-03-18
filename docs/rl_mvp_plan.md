# RL 方向最小路线规划

## 目标
用最少的代码实现一个能工作的 RL 控制器，与 LQR 进行对比验证。

## 最小可行产品 (MVP)

### 核心组件（必须）
1. **Gymnasium 环境包装** - 将倒立摆包装为 RL 环境
2. **PPO 控制器** - 使用 Stable-Baselines3
3. **训练脚本** - 训练 RL 策略
4. **对比实验** - RL vs LQR 性能对比

### 非核心（后续添加）
- 自定义 RL 算法
- 复杂仿真环境
- 多任务训练
- 实机部署

## 实施步骤

### Step 1: 环境准备 (5分钟)
```bash
pip install gymnasium stable-baselines3
```

### Step 2: 实现 Gymnasium 环境 (30分钟)
- 包装 InvertedPendulum 为 Gym Env
- 定义状态空间、动作空间、奖励函数

### Step 3: 训练 PPO (10分钟)
- 使用 SB3 的 PPO 训练
- 保存模型

### Step 4: 对比实验 (15分钟)
- RL 控制器 vs LQR
- 生成对比图表

## 预期产出
1. `src/rl/pendulum_env.py` - RL 环境
2. `src/rl/rl_controller.py` - RL 控制器包装
3. `scripts/train_rl.py` - 训练脚本
4. `scripts/compare_rl_lqr.py` - 对比实验
5. 实验结果图

## 时间估算
- 总时间：1-2 小时
- 代码量：~200 行
