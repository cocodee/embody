# Hierarchical Policy

Hierarchical Policy 是层级策略。它把复杂任务拆成两个层次：

```text
高层策略：决定现在应该做哪个子任务
低层策略：执行具体连续动作
```

## 1. 为什么需要层级策略

很多具身智能任务很长：

```text
打开抽屉 -> 拿出杯子 -> 放到桌上 -> 关上抽屉
```

如果一个低层策略直接从图像和语言预测所有动作，它需要同时解决任务规划、目标选择和控制细节，难度很高。

层级策略把问题拆开：

- 高层负责语义和任务阶段
- 低层负责运动控制

## 2. 典型结构

```text
图像 + 语言 + 历史状态
        -> 高层 planner
        -> subgoal / skill / waypoint
        -> 低层 controller
        -> robot action
```

pi0.5 这类系统中，经常会出现类似高层决策和低层动作专家的分工。

## 3. 常见高层输出

- 子任务：pick, place, open, close
- 目标物体：red cup, drawer handle
- 目标位置：桌面左侧、容器中心
- skill id：抓取技能、放置技能、导航技能
- waypoint：中间路径点

## 4. 本目录示例

示例文件：

```text
hierarchical_policy/hierarchical_policy_demo.py
```

它演示一个高层 planner 把“把杯子放进碗里”拆成多个子任务，低层 controller 输出每一步动作。

运行：

```bash
conda run -n embody python hierarchical_policy/hierarchical_policy_demo.py
```
