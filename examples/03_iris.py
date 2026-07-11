"""Classify the iris dataset with a 4 -> 6 -> 3 ReLU network trained by Adam.

Loads the vendored iris.csv, one-hot encodes the species, takes the first 30
samples of each class (90 training samples), and trains a two-layer network.
The network is applied per sample and the L2 loss is summed over the batch.
"""

import os
import sys
import csv
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    l2_loss,
    sampling_obj,
    adam_gd,
    AdamConfig,
    network_shape_list,
    init_theta,
    k_relu_linear_out,
)

ONE_HOT = {
    "setosa": [1.0, 0.0, 0.0],
    "versicolor": [0.0, 1.0, 0.0],
    "virginica": [0.0, 0.0, 1.0],
}


def load_iris():
    """Load iris.csv (path resolved relative to this file), one-hot the species."""
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "iris.csv")
    xs, ys = [], []
    with open(data_path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            xs.append([float(v) for v in row[:4]])
            ys.append(ONE_HOT[row[4]])
    # CSV order is 50 setosa, 50 versicolor, 50 virginica; take first 30 of each.
    selection = list(range(30)) + list(range(50, 80)) + list(range(100, 130))
    return [xs[i] for i in selection], [ys[i] for i in selection]


# We use k_relu_linear_out (ReLU hidden layers, LINEAR output layer).
# Applying ReLU to the output layer (plain k_relu) kills training on this task:
# the negative pre-activations needed to fit one-hot targets get clipped and the
# gradient dies -- loss stays frozen at exactly len(samples). See README.
def iris_model(xs):
    """Apply the 4->6->3 network to each sample in the batch."""
    def with_theta(theta):
        return [k_relu_linear_out(2)(x)(theta) for x in xs]
    return with_theta


def full_loss(xs, ys, theta):
    # l2_loss sums squared error per sample (rank-1); sum again for a scalar.
    return sum(l2_loss(iris_model)(xs, ys)(theta))


def argmax(vec):
    return max(range(len(vec)), key=lambda i: vec[i])


def accuracy(xs, ys, theta):
    preds = iris_model(xs)(theta)
    correct = sum(1 for p, y in zip(preds, ys) if argmax(p) == argmax(y))
    return correct / len(ys)


def main():
    random.seed(0)  # reproducible He initialization and batch sampling
    xs, ys = load_iris()

    theta = init_theta(network_shape_list([6, 3], 4))
    print(f"Training samples: {len(xs)} ({len(xs) // 3} per class)")
    print(f"Initial loss: {full_loss(xs, ys, theta):.4f}")

    objective = sampling_obj(l2_loss(iris_model), xs, ys, batch_size=8)
    config = AdamConfig(lr=0.01, revs=1000, decay=0.9, momentum=0.85, eps=1e-8)
    final_theta = adam_gd(objective, theta, config)[-1]

    print(f"Final loss:   {full_loss(xs, ys, final_theta):.4f}")
    print(f"Training accuracy: {accuracy(xs, ys, final_theta):.4f}")

    print("\nPredictions for the first 2 samples of each class:")
    class_names = ["setosa", "versicolor", "virginica"]
    starts = [(0, "setosa"), (30, "versicolor"), (60, "virginica")]
    for start, name in starts:
        for i in (start, start + 1):
            pred = iris_model([xs[i]])(final_theta)[0]
            rounded = [round(v, 3) for v in pred]
            print(f"  {name:<11} -> {rounded}  (predicted: {class_names[argmax(pred)]})")


if __name__ == "__main__":
    main()
