# Robot Data Pipeline

Robot Data Pipeline 是机器人学习中非常重要但容易被忽视的一部分。模型能不能学好，往往取决于数据是否组织正确。

## 1. 常见数据单位

### 1.1 Step

单个时间步：

```text
observation_t, action_t, reward_t, done_t
```

### 1.2 Episode

一次完整任务轨迹：

```text
step_0 -> step_1 -> ... -> step_T
```

### 1.3 Trajectory Window

训练动作 chunk 或历史模型时，经常从 episode 中切窗口：

```text
过去 K 帧观测 + 未来 H 步动作
```

## 2. VLA 数据通常包含什么

- RGB 图像路径或图像数组
- 深度图
- 语言指令
- 机器人状态
- 末端执行器动作
- 夹爪动作
- episode id
- 时间戳
- 成功/失败标签

## 3. 数据流水线常做的事

- 读取 episode
- 对齐多相机和机器人状态时间戳
- 归一化动作和状态
- 切分训练窗口
- 过滤失败或异常数据
- 组成 batch
- 喂给 VLA、Diffusion Policy 或 Flow Matching Policy

## 4. 本目录示例

示例文件：

```text
robot_data_pipeline/robot_data_pipeline_demo.py
```

它构造两个玩具 episode，演示如何切出训练样本：

```text
history observations -> future action chunk
```

运行：

```bash
conda run -n embody python robot_data_pipeline/robot_data_pipeline_demo.py
```
