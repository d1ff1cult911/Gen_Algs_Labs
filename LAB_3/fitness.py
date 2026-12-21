import numpy as np


COMPLEXITY_PENALTY = 0.01


def calculate_fitness(expression, x, y):
    predictions = expression.evaluate(x)

    if not np.all(np.isfinite(predictions)):
        return float("inf")

    mae = np.mean(np.abs(y - predictions))
    penalty = COMPLEXITY_PENALTY * expression.complexity()

    return float(mae + penalty)


def calculate_mae(expression, x, y):
    predictions = expression.evaluate(x)

    if not np.all(np.isfinite(predictions)):
        return float("inf")

    return float(np.mean(np.abs(y - predictions)))