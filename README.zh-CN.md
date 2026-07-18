# Tiny Learner

[English](README.md) | **中文**

一个用纯 Python 从零实现的微型深度学习栈：反向模式自动微分、用嵌套列表表示的
张量、四个优化器（SGD / 动量 / RMSProp / Adam），以及一个真实训练收敛、能分类
鸢尾花的小型 ReLU 网络。**零依赖**——`git clone` 下来就能跑。

概念来自《The Little Learner: A Straight Line to Deep Learning》这本书；这里的
代码是从该书的 Scheme 原版实现 [malt](https://github.com/themetaschemer/malt)
用 Python 重写的。本仓库是我的博客系列
[《零基础深度学习（The Tiny Learner）》](https://raycc.org/series/the-tiny-learner/)
的配套代码——系列文章逐篇推导了这里的每一个部件。代码和注释是英文，讲解文章
是中文。

它的目的不是性能，而是**可读性**：每个文件都短到可以在一次专注中读完，
每个抽象都对应系列文章里推导过的一个概念。

## 快速开始

```bash
git clone https://github.com/Raycc-lang/tiny-learner.git && cd tiny-learner

python3 examples/01_fit_a_line.py          # 拟合直线（对应第一、二篇）
python3 examples/02_quadratic_and_plane.py # 二次函数与平面（第二、三篇）
python3 examples/03_iris.py                # 用自己的引擎训练神经网络分类鸢尾花
python3 examples/04_engines_benchmark.py   # 三个自动微分引擎的对比与基准测试
```

要求 Python ≥ 3.10，无需安装任何东西（可选装 numpy 以启用第三个引擎：`pip install numpy`）。

求梯度的最小示例：

```python
from tiny_learner import nabla, add_00, mul_00

# f(x) = x² + 3x，在 x = 2 处的梯度应为 2x + 3 = 7
grad = nabla(lambda th: add_00(mul_00(th[0], th[0]), mul_00(3.0, th[0])), [2.0])
print(grad)  # [7.0]
```

## 模块与系列文章的对照

| 模块 | 内容 | 对应文章 |
|---|---|---|
| `tiny_learner/tensor.py` | 张量（嵌套列表）、rank/shape、ext1/ext2 广播 | [（三）张量](https://raycc.org/jekyll/update/2025/06/07/tensor.html) |
| `tiny_learner/dual.py` | Dual 数、link 闭包、反向传播、prim1/prim2 | [（五）自动微分](https://raycc.org/jekyll/update/2025/07/27/autodiff.html) |
| `tiny_learner/loss.py` | L2 损失、小批量采样 | [（一）核心优化机制](https://raycc.org/jekyll/update/2025/05/22/core-optimization.html)、[（四）优化器](https://raycc.org/jekyll/update/2025/06/19/optimizer.html) |
| `tiny_learner/optimizers.py` | 梯度下降构建器、动量、RMSProp、Adam | [（二）梯度下降](https://raycc.org/jekyll/update/2025/05/25/gradient-descent.html)、[（四）优化器](https://raycc.org/jekyll/update/2025/06/19/optimizer.html) |
| `tiny_learner/network.py` | ReLU 层、k 层网络、He 初始化、Block 组合 | 系列后续文章（尚未发布） |
| `tiny_learner/engines/` | 三个可互换的自动微分引擎（见下） | 系列番外"自动微分 2.0"（尚未发布） |

## 三个引擎，可互换

自动微分有三个实现，暴露相同的运算接口（`nabla`、`tadd`、`tmul`、`tsum`、`dot`……），
可以喂给同一套优化器：

| 引擎 | 计算图节点 | 元素计算 | 依赖 |
|---|---|---|---|
| `system_a`（默认，即 dual.py + tensor.py） | 标量 | Python | 无 |
| `system_b` | **整个张量** | Python | 无 |
| `system_b_numpy` | 整个张量 | NumPy（C） | numpy（可选） |

```python
from tiny_learner.engines import get_engine, make_adam_gd

engine = get_engine("system_b")          # 或 "system_a" / "system_b_numpy"
adam = make_adam_gd(engine)              # 同一个优化器工厂，任何引擎都能用
```

`examples/04_engines_benchmark.py` 在相同任务上实测三者。一个诚实的结果：小任务上
System A 反而最快（张量节点有管理开销）；在 30×30 的任务上，"张量级图"本身带来约
1.6× 提速，而向量化带来约 **300×**——深度学习框架的速度是"结构 + 向量化"两层
叠出来的，且贡献极不成比例。

## 测试

```bash
pip install pytest
python3 -m pytest tests/ -q     # numpy 未安装时自动跳过 numpy 引擎的用例
```

部分测试直接锚定系列文章中的手算例子。例如自动微分一文手工推导了
f(x) = sin(x² + 3x) 在 x = 2 处的值 ≈ −0.544、梯度 ≈ −5.8735——
测试断言引擎给出完全相同的数字。文章和代码互相验证。

## 一个有趣的发现：不要在输出层上用 ReLU

组装这个仓库时，我对比了两种 k 层网络（3 个随机种子、相同的 Adam 配置、
相同数据）在鸢尾花任务上的表现：

| 变体 | 平均最终损失 | 平均训练准确率 |
|---|---|---|
| `k_relu`（输出层也过 ReLU） | 90.0000（完全冻结） | 0.3333 |
| `k_relu_linear_out`（输出层线性） | 30.59 | 0.826 |

`k_relu` 的损失在所有种子下都恰好停在 90.0——即样本数 × 1.0，说明网络输出
全为零：拟合 one-hot 目标需要负的预激活值，而输出层的 ReLU 把它们全部裁剪掉，
梯度随之死亡。准确率 0.3333 也是假象（全零输出的 argmax 恒为 0，恰好对上
30 个 setosa 样本）。

所以：**请使用 `k_relu_linear_out`**。`k_relu` 保留在代码中作为一个值得研究的
失败案例。

## 与博客文章的已知差异

- `revise` 返回完整的训练历史（列表），文章中展示的是只返回最终参数的简化版本。
- 广播语义按尾部维度对齐，与 NumPy 一致。因此
  `tadd([1,2], [[1,1],[2,2]])` 得到 `[[2,3],[3,4]]`；三个引擎在相同输入上
  使用相同的广播规则。（三）中展示的简化版 `desc` 没有长度为 1 的广播分支，
  遇到不兼容的形状也不报错；本库会广播长度为 1 的维度，并对不兼容的形状
  （包括 `dot` 的末维不等）抛出 `ValueError`。
- 网络对批量输入需要逐样本映射：`[model(x)(theta) for x in batch]`，
  而不是直接传入整个批次（见 `examples/03_iris.py`）。

## 工具说明

在本项目中使用Claude Code承担组织工作：包结构、测试脚手架、示例与文档。
如果你发现 bug 或讲错的地方，欢迎指出。

## License

MIT
