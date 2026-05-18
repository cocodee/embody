# Multimodal Fusion

Multimodal Fusion 是多模态融合。它回答一个核心问题：图像、语言、机器人状态这些不同来源的信息，如何合在一起用于动作决策。

## 1. 输入模态

具身智能模型常见输入包括：

- 图像：RGB、深度图、多相机
- 语言：任务指令、对话历史
- 状态：关节角、夹爪状态、末端位姿
- 历史：过去的观测和动作

每种模态先被编码成向量或 token：

```text
image -> image tokens
text -> text tokens
state -> state token
```

## 2. 常见融合方式

### 2.1 拼接

```text
[image_tokens, text_tokens, state_tokens] -> Transformer
```

简单直接，是 VLA 常见做法。

### 2.2 Cross Attention

让一种模态查询另一种模态。例如文本 token 去关注图像 token：

```text
text query attends to image keys and values
```

适合找“红色杯子在哪里”这类视觉语言对齐问题。

### 2.3 FiLM / 条件调制

语言或状态生成缩放和偏置，调制视觉特征：

```text
conditioned_feature = gamma * visual_feature + beta
```

## 3. 本目录示例

示例文件：

```text
multimodal_fusion/multimodal_fusion_demo.py
```

它用一个小型注意力机制演示：语言查询如何在视觉物体 token 中找到目标，然后结合机器人状态选择动作。

运行：

```bash
conda run -n embody python multimodal_fusion/multimodal_fusion_demo.py
```
