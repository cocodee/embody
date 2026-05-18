# 具身智能 VLA 学习路线记录

在已经学习 `vit` 和 `flow_matching` 之后，建议继续学习以下模块。它们是 pi0.5、SmolVLA、RT-2、RT-X、Diffusion Policy 等具身智能系统中经常出现的基础组件。

| 顺序 | 模块 | 目录 | 重点 |
| --- | --- | --- | --- |
| 1 | VLA 架构 | `vla_architecture` | 图像、语言、机器人状态如何共同决定动作 |
| 2 | Action Tokenization | `action_tokenization` | 把连续动作变成离散 token |
| 3 | Imitation Learning | `imitation_learning` | 从专家演示做行为克隆 |
| 4 | Action Chunking | `action_chunking` | 一次预测未来多步动作 |
| 5 | Diffusion Policy | `diffusion_policy` | 用扩散生成连续动作轨迹 |
| 6 | Hierarchical Policy | `hierarchical_policy` | 高层任务规划 + 低层控制 |
| 7 | Multimodal Fusion | `multimodal_fusion` | 视觉、语言、状态 token 的融合 |
| 8 | Robot Data Pipeline | `robot_data_pipeline` | 机器人数据集、episode、trajectory、batch |

运行这些示例使用 conda 环境：

```bash
conda activate embody
python3 vla_architecture/vla_architecture_demo.py
```

也可以不激活环境，直接使用：

```bash
conda run -n embody python vla_architecture/vla_architecture_demo.py
```
