# Diffusion Policy

Diffusion Policy 是把扩散生成模型用于机器人动作生成的方法。它和 Flow Matching 一样，都适合生成连续、多模态的动作轨迹。

## 1. 核心思想

训练时，从专家动作 `x0` 出发，逐步加入噪声：

```text
clean action -> noisy action
```

模型学习在给定观测条件下，把噪声去掉：

```text
denoise(noisy_action, timestep, condition) -> noise 或 clean action
```

采样时，从随机噪声动作开始，反复去噪，得到机器人动作：

```text
random noise -> action chunk
```

## 2. 为什么适合机器人

机器人动作往往不是唯一答案。例如抓杯子可以从不同方向接近，导航可以走不同路径。Diffusion Policy 可以从噪声中采样出多种合理轨迹，比简单回归更适合多模态动作。

## 3. 和 Flow Matching 的区别

| 维度 | Diffusion Policy | Flow Matching |
| --- | --- | --- |
| 训练目标 | 学习去噪 | 学习速度场 |
| 采样过程 | 多步反向去噪 | ODE 积分 |
| 直观理解 | 把嘈杂动作擦干净 | 把噪声动作搬到专家动作 |
| 输出 | 常见为动作 chunk | 常见为动作或动作 chunk |

## 4. 在 VLA 中的位置

```text
图像 + 语言 + 状态 -> 条件特征
随机动作轨迹噪声 -> Diffusion Policy -> 未来 H 步动作
```

## 5. 本目录示例

示例文件：

```text
diffusion_policy/diffusion_policy_demo.py
```

它用标准库实现一个极简一维扩散策略：根据目标方向条件，学习从 noisy action 中恢复 clean action。

运行：

```bash
conda run -n embody python diffusion_policy/diffusion_policy_demo.py
```
