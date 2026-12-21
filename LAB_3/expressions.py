import copy
from dataclasses import dataclass

import numpy as np


FUNCTIONS = ("+", "-", "*", "/")
TERMINALS = ("x", "const")
MAX_VALUE = 1_000_000
EPSILON = 1e-6


@dataclass
class Node:
    op: str
    value: float = None
    left: object = None
    right: object = None

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)

        if self.op == "x":
            return x

        if self.op == "const":
            return np.full_like(x, self.value, dtype=float)

        left = self.left.evaluate(x)
        right = self.right.evaluate(x)

        with np.errstate(all="ignore"):
            if self.op == "+":
                result = left + right
            elif self.op == "-":
                result = left - right
            elif self.op == "*":
                result = left * right
            elif self.op == "/":
                result = np.where(
                    np.abs(right) < EPSILON,
                    left,
                    left / np.where(np.abs(right) < EPSILON, 1, right),
                )
            else:
                raise ValueError(f"Неизвестная операция: {self.op}")

        return np.nan_to_num(
            result,
            nan=0.0,
            posinf=MAX_VALUE,
            neginf=-MAX_VALUE,
        ).clip(-MAX_VALUE, MAX_VALUE)

    def complexity(self):
        if self.op in TERMINALS:
            return 1
        return 1 + self.left.complexity() + self.right.complexity()

    def depth(self):
        if self.op in TERMINALS:
            return 1
        return 1 + max(self.left.depth(), self.right.depth())

    def clone(self):
        return copy.deepcopy(self)

    def __str__(self):
        if self.op == "x":
            return "x"

        if self.op == "const":
            return f"{self.value:.3f}"

        return f"({self.left} {self.op} {self.right})"


def random_terminal(rng):
    if rng.random() < 0.5:
        return Node("x")

    value = float(rng.uniform(-5, 5))
    return Node("const", value=value)


def random_tree(rng, max_depth, method="grow"):
    if max_depth <= 1:
        return random_terminal(rng)

    if method == "grow" and rng.random() < 0.3:
        return random_terminal(rng)

    op = rng.choice(FUNCTIONS)

    return Node(
        op=str(op),
        left=random_tree(rng, max_depth - 1, method),
        right=random_tree(rng, max_depth - 1, method),
    )


def get_subtree(node, path):
    current = node

    for direction in path:
        current = current.left if direction == "left" else current.right

    return current


def get_all_paths(node, path=()):
    paths = [path]

    if node.op not in TERMINALS:
        paths.extend(get_all_paths(node.left, path + ("left",)))
        paths.extend(get_all_paths(node.right, path + ("right",)))

    return paths


def replace_subtree(node, path, replacement):
    result = node.clone()

    if not path:
        return replacement.clone()

    current = result

    for direction in path[:-1]:
        current = current.left if direction == "left" else current.right

    if path[-1] == "left":
        current.left = replacement.clone()
    else:
        current.right = replacement.clone()

    return result