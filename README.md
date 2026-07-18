# Tiny Learner

**English** | [中文](README.zh-CN.md)

A tiny, readable deep-learning stack in pure Python: reverse-mode automatic
differentiation, tensors as nested lists, four optimizers (SGD / Momentum /
RMSProp / Adam), and a small ReLU network that learns to classify iris flowers.
**Zero dependencies** — `git clone` and run.

The concepts come from the book *The Little Learner: A Straight Line to Deep
Learning*; the code here is rewritten in Python from the book's original Scheme
implementation, [malt](https://github.com/themetaschemer/malt). This repo is the
companion code for my Chinese blog series
[零基础深度学习（The Tiny Learner）](https://raycc.org/series/the-tiny-learner/),
which derives every piece of it step by step. Code and comments are in English;
the explanatory articles are in Chinese.

The goal is not performance but **readability**: every file is short enough to
read in one sitting, and every abstraction maps to a concept derived in the
series.

## Quick start

```bash
git clone https://github.com/Raycc-lang/tiny-learner.git && cd tiny-learner

python3 examples/01_fit_a_line.py          # fit a line (posts 1–2)
python3 examples/02_quadratic_and_plane.py # quadratic & plane (posts 2–3)
python3 examples/03_iris.py                # train a neural net on iris with our own engine
python3 examples/04_engines_benchmark.py   # compare & benchmark the three autodiff engines
```

Requires Python ≥ 3.10, nothing to install (optionally `pip install numpy` to
enable the third engine).

Minimal gradient example:

```python
from tiny_learner import nabla, add_00, mul_00

# f(x) = x² + 3x; the gradient at x = 2 should be 2x + 3 = 7
grad = nabla(lambda th: add_00(mul_00(th[0], th[0]), mul_00(3.0, th[0])), [2.0])
print(grad)  # [7.0]
```

## Modules mapped to the blog series

| Module | Contents | Article (Chinese) |
|---|---|---|
| `tiny_learner/tensor.py` | tensors (nested lists), rank/shape, ext1/ext2 broadcasting | [(三) Tensors](https://raycc.org/jekyll/update/2025/06/07/tensor.html) |
| `tiny_learner/dual.py` | Dual numbers, link closures, backprop, prim1/prim2 | [(五) Autodiff](https://raycc.org/jekyll/update/2025/07/27/autodiff.html) |
| `tiny_learner/loss.py` | L2 loss, mini-batch sampling | [(一) Core optimization](https://raycc.org/jekyll/update/2025/05/22/core-optimization.html), [(四) Optimizers](https://raycc.org/jekyll/update/2025/06/19/optimizer.html) |
| `tiny_learner/optimizers.py` | gradient-descent builder, Momentum, RMSProp, Adam | [(二) Gradient descent](https://raycc.org/jekyll/update/2025/05/25/gradient-descent.html), [(四) Optimizers](https://raycc.org/jekyll/update/2025/06/19/optimizer.html) |
| `tiny_learner/network.py` | ReLU layers, k-layer networks, He init, block composition | upcoming post |
| `tiny_learner/engines/` | three interchangeable autodiff engines (below) | upcoming "Autodiff 2.0" post |

## Three engines, interchangeable

Automatic differentiation has three implementations exposing the same operation
interface (`nabla`, `tadd`, `tmul`, `tsum`, `dot`, …), all usable with the same
optimizers:

| Engine | Graph node | Elementwise compute | Dependency |
|---|---|---|---|
| `system_a` (default; dual.py + tensor.py) | scalar | Python | none |
| `system_b` | **whole tensor** | Python | none |
| `system_b_numpy` | whole tensor | NumPy (C) | numpy (optional) |

```python
from tiny_learner.engines import get_engine, make_adam_gd

engine = get_engine("system_b")          # or "system_a" / "system_b_numpy"
adam = make_adam_gd(engine)              # same optimizer factory works with any engine
```

`examples/04_engines_benchmark.py` measures all three on identical tasks. An
honest result: on small tasks System A is actually the fastest (tensor nodes
carry bookkeeping overhead); on a 30×30 task, the tensor-level graph alone buys
about 1.6×, while vectorization buys about **300×** — the speed of deep-learning
frameworks is "structure + vectorization" stacked, and the two contributions are
wildly unequal.

## Tests

```bash
pip install pytest
python3 -m pytest tests/ -q     # numpy engine cases auto-skip if numpy is absent
```

Some tests anchor directly to hand-computed examples from the series. The
autodiff post derives by hand that f(x) = sin(x² + 3x) at x = 2 has value
≈ −0.544 and gradient ≈ −5.8735 — the tests assert the engines produce exactly
those numbers. The articles and the code verify each other.

## A fun finding: don't put ReLU on the output layer

While assembling this repo I compared two k-layer network variants (3 random
seeds, identical Adam config, identical data) on the iris task:

| Variant | Mean final loss | Mean training accuracy |
|---|---|---|
| `k_relu` (ReLU on the output layer too) | 90.0000 (fully frozen) | 0.3333 |
| `k_relu_linear_out` (linear output layer) | 30.59 | 0.826 |

Under every seed, `k_relu`'s loss stops at exactly 90.0 — the sample count ×
1.0 — meaning the network outputs all zeros: fitting one-hot targets requires
negative pre-activations, the output ReLU clips them all away, and the gradients
die. The 0.3333 accuracy is also an illusion (argmax of all-zero outputs is
always 0, which happens to match the 30 setosa samples).

So: **use `k_relu_linear_out`**. `k_relu` stays in the code as a failure case
worth studying.

## Known differences from the blog posts

- `revise` returns the full training history (a list); the posts show a simplified version returning only the final parameters.
- Broadcasting aligns trailing dimensions, as in NumPy — so `tadd([1,2], [[1,1],[2,2]])` gives `[[2,3],[3,4]]`, and all three engines share the same rules. The simplified `desc` printed in post (三) has no length-1 broadcast branch and doesn't reject incompatible shapes; this library broadcasts length-1 dimensions and raises `ValueError` on incompatible shapes (including unequal final dimensions in `dot`).
- Networks map over batches sample by sample: `[model(x)(theta) for x in batch]`, not a whole batch at once (see `examples/03_iris.py`).

## Tools

Claude Code was used to organize it into this repository: package layout, test
scaffolding, examples, and documentation. 
If you find a bug or a wrong explanation, please open an issue.

## License

MIT
