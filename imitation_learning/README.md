# Imitation Learning

Imitation Learning 是让机器人从专家演示中学习策略。最常见的形式是 Behavior Cloning，也就是把专家动作当作监督学习标签。

## 1. 基本形式

数据集由很多条演示组成：

```text
observation_t -> expert_action_t
```

模型学习：

```text
policy(observation_t) ≈ expert_action_t
```

损失函数通常是：

```text
MSE(predicted_action, expert_action)
```

如果动作被离散成 token，也可以用交叉熵损失。

## 2. 在具身智能中的作用

VLA、Diffusion Policy、Flow Matching Policy 的训练数据通常都来自：

- 人类遥操作
- 脚本专家
- 强化学习专家
- 真实机器人收集的成功轨迹
- 仿真环境生成的数据

模仿学习是这些数据变成策略模型的基础。

## 3. 常见问题

- 分布偏移：机器人犯一点错后进入专家数据没覆盖的状态。
- 多模态动作：同一状态可能有多种正确动作，简单 MSE 会平均。
- 数据质量：失败演示、延迟、传感器噪声会影响策略。
- 长程任务：单步模仿容易缺少长期规划能力。

Flow Matching、Diffusion Policy、Action Chunking 和 Hierarchical Policy 都是在缓解这些问题。

## 4. 本目录示例

示例文件：

```text
imitation_learning/imitation_learning_demo.py
```

它用标准库实现一个线性策略，通过梯度下降模仿专家移动动作。

运行：

```bash
conda run -n embody python imitation_learning/imitation_learning_demo.py
```
