
import csv

import numpy as np

from baseline import LinearRegressionBaseline
from config import TEST_FILE, TRAIN_FILE
from fitness import calculate_fitness, calculate_mae
from genetic_programming import GeneticProgramming


def load_dataset(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def run_single_experiment(x_train, y_train, seed):
    algorithm = GeneticProgramming(
        x_train,
        y_train,
        seed=seed,
        population_size=100,
        generations=100,
        max_depth=6,
        tournament_size=5,
        elite_size=2,
        crossover_rate=0.8,
        mutation_rate=0.2,
    )

    best_expression, history = algorithm.run()

    return {
        "seed": seed,
        "expression": best_expression,
        "fitness": calculate_fitness(
            best_expression,
            x_train,
            y_train,
        ),
        "train_mae": calculate_mae(
            best_expression,
            x_train,
            y_train,
        ),
        "history": history,
    }


def main():
    x_train, y_train = load_dataset(TRAIN_FILE)
    x_test, y_test = load_dataset(TEST_FILE)

    results = []

    for seed in range(20):
        result = run_single_experiment(
            x_train,
            y_train,
            seed=seed,
        )
        results.append(result)

        print(
            f"Запуск {seed + 1:02d}/20: "
            f"fitness={result['fitness']:.5f}, "
            f"train MAE={result['train_mae']:.5f}, "
            f"узлов={result['expression'].complexity()}"
        )

    results.sort(key=lambda item: item["fitness"])
    best_result = results[0]

    best_expression = best_result["expression"]

    test_mae = calculate_mae(
        best_expression,
        x_test,
        y_test,
    )

    baseline = LinearRegressionBaseline()
    baseline.fit(x_train, y_train)
    baseline_test_mae = baseline.mae(x_test, y_test)

    print("\nЛУЧШЕЕ РЕШЕНИЕ GP")
    print("Формула:", best_expression)
    print("Количество узлов:", best_expression.complexity())
    print("Глубина:", best_expression.depth())
    print(f"Train MAE: {best_result['train_mae']:.5f}")
    print(f"Test MAE:  {test_mae:.5f}")
    print(f"Fitness:   {best_result['fitness']:.5f}")

    print("\nЛИНЕЙНАЯ РЕГРЕССИЯ")
    print("Формула:", baseline)
    print(f"Test MAE: {baseline_test_mae:.5f}")

    print("\nТРИ РЕШЕНИЯ РАЗНОЙ СЛОЖНОСТИ")

    selected = []
    used_complexities = set()

    for result in results:
        complexity = result["expression"].complexity()

        if complexity not in used_complexities:
            selected.append(result)
            used_complexities.add(complexity)

        if len(selected) == 3:
            break

    for index, result in enumerate(selected, start=1):
        expression = result["expression"]

        print(f"\nРешение {index}")
        print("Формула:", expression)
        print("Количество узлов:", expression.complexity())
        print("Глубина:", expression.depth())
        print(f"Train MAE: {result['train_mae']:.5f}")
        print(
            f"Test MAE: "
            f"{calculate_mae(expression, x_test, y_test):.5f}"
        )

    with open(
        "experiment_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed",
            "expression",
            "complexity",
            "depth",
            "fitness",
            "train_mae",
            "test_mae",
        ])

        for result in results:
            expression = result["expression"]

            writer.writerow([
                result["seed"],
                str(expression),
                expression.complexity(),
                expression.depth(),
                result["fitness"],
                result["train_mae"],
                calculate_mae(expression, x_test, y_test),
            ])

    with open(
        "convergence.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["generation", "fitness"])

        for generation, fitness in enumerate(best_result["history"]):
            writer.writerow([generation, fitness])

    gp_predictions = best_expression.evaluate(x_test)
    baseline_predictions = baseline.predict(x_test)

    with open(
        "visualization_data.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "x",
            "actual",
            "gp_prediction",
            "baseline_prediction",
        ])

        for row in zip(
            x_test,
            y_test,
            gp_predictions,
            baseline_predictions,
        ):
            writer.writerow(row)

    print("\nРезультаты сохранены:")
    print("experiment_results.csv")
    print("convergence.csv")
    print("visualization_data.csv")


if __name__ == "__main__":
    main()
