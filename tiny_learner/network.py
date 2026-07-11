"""A tiny neural-network layer kit: ReLU dense layers, blocks, and initialization.

Layers are curried as ``layer(input)(theta)``. ``Block`` pairs a layer function
with the shape list of the parameters it consumes, so blocks compose while
tracking how many theta entries each stage takes. He initialization seeds weight
matrices; biases start at zero.
"""

from collections.abc import Callable
from dataclasses import dataclass
import math
import random

from .dual import Scalar, Dual, is_dual, get_r, get_k
from .tensor import Tensor, ext1, tadd, star2_1


def rectify_0(d: Scalar) -> Scalar:
    """ReLU on a scalar; gradient passes through only where the input is positive."""
    r = get_r(d)
    result = max(0.0, r)

    if not is_dual(d):
        return result

    def link(_, g, grad_tape):
        grad = g if r > 0.0 else 0.0
        k = get_k(d)
        return k(d, grad, grad_tape)

    return Dual(result, link)


rectify = ext1(rectify_0, 0)


def linear1_1(t: Scalar) -> Callable[[Scalar], Scalar]:
    return lambda theta: theta[0] * t + theta[1]


def relu1_1(t: Scalar) -> Callable[[Scalar], Scalar]:
    return lambda theta: rectify(linear1_1(t)(theta))


def linear(t: Tensor) -> Callable[[Tensor], Tensor]:
    # theta[0]: weight matrix, theta[1]: bias vector.
    return lambda theta: tadd(star2_1(theta[0], t), theta[1])


def relu(t: Tensor) -> Callable[[Tensor], Tensor]:
    return lambda theta: rectify(linear(t)(theta))


def k_relu(k: int) -> Callable[[Tensor], Callable[[list[Tensor]], Tensor]]:
    """k-layer network with ReLU on every layer, including the output.

    NOTE: rectifying the OUTPUT layer usually breaks regression onto one-hot
    targets -- negative pre-activations are clipped and gradients die (loss
    freezes at the sample count). Kept for study; prefer k_relu_linear_out.
    """
    def network_constructor(t: Tensor) -> Callable[[list[Tensor]], Tensor]:
        def layer_fn(theta: list[Tensor]) -> Tensor:
            if k == 0:
                return t
            else:
                first_output = relu(t)(theta[:2])
                return k_relu(k - 1)(first_output)(theta[2:])
        return layer_fn
    return network_constructor


def k_relu_linear_out(k: int) -> Callable[[Tensor], Callable[[list[Tensor]], Tensor]]:
    """k-layer network with ReLU on hidden layers and a linear final layer."""
    def network_constructor(t: Tensor) -> Callable[[list[Tensor]], Tensor]:
        def layer_fn(theta: list[Tensor]) -> Tensor:
            if k == 0:
                return t
            elif k == 1:
                return linear(t)(theta[:2])
            else:
                first_output = relu(t)(theta[:2])
                return k_relu_linear_out(k - 1)(first_output)(theta[2:])
        return layer_fn
    return network_constructor


@dataclass
class Block:
    """Associates a layer function with the shape list of its parameters."""
    layer_fn: Callable
    shape_list: list[tuple[int, ...]]

    def __post_init__(self):
        if not self.shape_list:
            raise ValueError("Block must have at least one shape")


def block_fn(block: Block) -> Callable:
    """Extract the layer function from a block."""
    return block.layer_fn


def block_ls(block: Block) -> list[tuple[int, ...]]:
    """Extract the shape list from a block."""
    return block.shape_list


def block_compose(f: Callable, g: Callable, j: int) -> Callable:
    """Compose block functions, where ``f`` consumes ``j`` parameters from theta."""
    def composed_fn(t: Tensor) -> Callable:
        def inner(theta: list[Tensor]) -> Tensor:
            f_result = f(t)(theta[:j])
            return g(f_result)(theta[j:])
        return inner
    return composed_fn


def stack2(ba: Block, bb: Block) -> Block:
    """Stack two blocks into one."""
    param_count = len(ba.shape_list)
    composed_fn = block_compose(ba.layer_fn, bb.layer_fn, param_count)
    combined_shapes = ba.shape_list + bb.shape_list
    return Block(composed_fn, combined_shapes)


def stack_blocks(blocks: list[Block]) -> Block:
    """Stack a list of blocks into a single block."""
    if not blocks:
        raise ValueError("Cannot stack empty list of blocks")

    if len(blocks) == 1:
        return blocks[0]

    result = blocks[0]
    for block in blocks[1:]:
        result = stack2(result, block)

    return result


def dense_block(input_length: int, num_neurons: int) -> Block:
    """Create a dense (ReLU) layer block."""
    shapes = [(num_neurons, input_length), (num_neurons,)]
    return Block(relu, shapes)


def dense_layer_shapes(m: int, n: int) -> list[tuple[int, ...]]:
    """Shape list for a dense layer with ``m`` neurons and input length ``n``."""
    return [(m, n), (m,)]


def network_shape_list(
    layer_widths: list[int], input_length: int
) -> list[tuple[int, ...]]:
    """Generate the flat shape list for a multi-layer network."""
    shapes = []
    current_input = input_length

    for width in layer_widths:
        shapes.extend(dense_layer_shapes(width, current_input))
        current_input = width

    return shapes


def zero_tensor(shape: tuple[int, ...]) -> Tensor:
    """Create a tensor of the given shape filled with zeros."""
    if len(shape) == 0:
        return 0.0
    elif len(shape) == 1:
        return [0.0] * shape[0]
    elif len(shape) == 2:
        return [[0.0] * shape[1] for _ in range(shape[0])]
    else:
        raise ValueError(f"Unsupported tensor shape: {shape}")


def random_tensor(center: float, variance: float, shape: tuple[int, ...]) -> Tensor:
    """Create a tensor of the given shape with Gaussian random values."""
    std_dev = math.sqrt(variance)

    if len(shape) == 0:
        return random.gauss(center, std_dev)
    elif len(shape) == 1:
        return [random.gauss(center, std_dev) for _ in range(shape[0])]
    elif len(shape) == 2:
        return [
            [random.gauss(center, std_dev) for _ in range(shape[1])]
            for _ in range(shape[0])
        ]
    else:
        raise ValueError(f"Unsupported tensor shape: {shape}")


def init_shape(shape: tuple[int, ...]) -> Tensor:
    """Initialize one parameter: zeros for biases, He init for weight matrices."""
    if len(shape) == 1:
        return zero_tensor(shape)
    elif len(shape) == 2:
        input_length = shape[1]
        variance = 2.0 / input_length
        return random_tensor(0.0, variance, shape)
    else:
        raise ValueError(f"Unsupported parameter shape: {shape}")


def init_theta(shapes: list[tuple[int, ...]]) -> list[Tensor]:
    """Initialize theta (list of parameters) from a shape list."""
    return [init_shape(shape) for shape in shapes]


def create_model(target_fn: Callable, theta: list[Tensor]) -> Callable:
    """Bind parameters to a target function to produce a plain input -> output model."""
    def model(input_tensor: Tensor) -> Tensor:
        return target_fn(input_tensor)(theta)
    return model
