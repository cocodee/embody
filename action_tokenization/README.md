# Action Tokenization

Action Tokenization 是把连续机器人动作变成离散 token 的方法。RT-2 这类模型会把动作表示成类似文本的 token，让视觉语言模型可以用 next-token prediction 的方式预测机器人动作。

## 1. 为什么需要动作 token

语言模型擅长预测 token：

```text
token_1, token_2, token_3 -> token_4
```

但机器人动作通常是连续值：

```text
[dx, dy, dz, droll, dpitch, dyaw, gripper]
```

Action Tokenization 的做法是把每个连续维度离散化。例如把 `dx` 从 `[-1, 1]` 切成 16 个 bin：

```text
dx = 0.34 -> DX_BIN_10
```

这样机器人动作就可以写成 token 序列：

```text
<DX_10> <DY_03> <DZ_08> <GRIPPER_CLOSE>
```

## 2. 优点和限制

优点：

- 可以复用语言模型训练范式
- 方便和文本 token 拼接
- 适合大规模离线数据预训练

限制：

- 离散化会损失精度
- bin 数太少会动作粗糙
- bin 数太多会增加预测难度
- 对高频低层控制不一定足够平滑

## 3. 在 VLA 中的位置

```text
图像 token + 文本 token + 状态 token + 历史动作 token
        -> Transformer
        -> 预测下一个动作 token
```

一些系统会先用 action token 做大规模预训练，再用连续动作头、Flow Matching 或 Diffusion Policy 做后训练。

## 4. 本目录示例

示例文件：

```text
action_tokenization/action_tokenization_demo.py
```

它演示：

- 连续动作如何量化成 token
- token 如何解码回连续动作
- 离散化误差是多少

运行：

```bash
conda run -n embody python action_tokenization/action_tokenization_demo.py
```
