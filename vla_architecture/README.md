# VLA 架构

VLA 是 Vision-Language-Action 的缩写，意思是把视觉、语言和机器人动作放进同一个策略系统中。RT-2、pi0.5、SmolVLA 这类模型都可以从这个角度理解。

## 1. 它解决什么问题

传统机器人策略通常只接收结构化状态，例如关节角、末端位姿、目标坐标。VLA 模型进一步接收：

- 图像：机器人看到什么
- 语言：人类希望机器人做什么
- 状态：机器人现在处于什么姿态
- 动作历史：前面做过什么

然后输出：

- 离散动作 token
- 连续控制量
- 未来一段动作序列
- 交给 Flow Matching 或 Diffusion Policy 的条件特征

## 2. 典型结构

```text
相机图像 -> Vision Encoder -> image tokens
语言指令 -> Language Model / Tokenizer -> text tokens
机器人状态 -> State Encoder -> state tokens

image tokens + text tokens + state tokens
        -> Transformer / Fusion Module
        -> Action Head
        -> robot actions
```

RT-2 更强调把动作也表示成语言 token，让 VLM 像预测文本一样预测机器人动作。SmolVLA 和 pi0.5 更常见的是用 VLM 提供条件表示，再用动作专家或 Flow Matching 生成连续动作。

## 3. 在具身智能中的意义

VLA 架构把“理解任务”和“执行任务”接起来。例如：

```text
图像：桌上有红杯子、蓝碗、积木
语言：把红杯子推到蓝碗旁边
状态：机械臂在桌子右侧
输出：未来 10 步末端执行器动作
```

模型必须同时理解物体、空间关系、语言目标和自身可执行动作。

## 4. 本目录示例

示例文件：

```text
vla_architecture/vla_architecture_demo.py
```

它用一个极简打分系统模拟 VLA：

- 图像编码器识别场景物体
- 文本编码器解析目标物体和动作意图
- 状态编码器判断夹爪状态
- 动作头根据融合特征选择动作

运行：

```bash
conda run -n embody python vla_architecture/vla_architecture_demo.py
```
