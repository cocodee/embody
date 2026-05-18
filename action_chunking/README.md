# Action Chunking

Action Chunking 是一次预测未来多步动作，而不是只预测下一步动作。它在机器人策略中非常常见，尤其适合机械臂操作。

## 1. 为什么不只预测单步动作

单步策略形式：

```text
observation_t -> action_t
```

问题是：

- 高频控制容易抖动
- 每一步都重新决策，可能缺少短期一致性
- 模型推理延迟会影响控制稳定性

Action Chunking 形式：

```text
observation_t -> [action_t, action_{t+1}, ..., action_{t+H-1}]
```

模型一次输出未来 `H` 步动作，执行时可以只执行前几步，然后滚动重规划。

## 2. 在 VLA 和策略模型中的位置

```text
视觉语言状态特征 -> Action Head -> 未来 H 步动作
```

Flow Matching 和 Diffusion Policy 也经常生成一个动作 chunk，而不是单个动作。

## 3. 优点

- 动作更连贯
- 能表达短期轨迹意图
- 降低模型调用频率
- 对真实机器人控制更稳定

## 4. 本目录示例

示例文件：

```text
action_chunking/action_chunking_demo.py
```

它演示一个机器人朝目标点移动时，单步动作和 chunk 动作的区别。

运行：

```bash
conda run -n embody python action_chunking/action_chunking_demo.py
```
