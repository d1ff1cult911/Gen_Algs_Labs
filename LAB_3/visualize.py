
import csv

import matplotlib.pyplot as plt
import numpy as np


def load_convergence():
    data = np.genfromtxt(
        "convergence.csv",
        delimiter=",",
        names=True,
    )

    return data["generation"], data["fitness"]


def load_visualization_data():
    data = np.genfromtxt(
        "visualization_data.csv",
        delimiter=",",
        names=True,
    )

    order = np.argsort(data["x"])

    return (
        data["x"][order],
        data["actual"][order],
        data["gp_prediction"][order],
        data["baseline_prediction"][order],
    )


def plot_convergence():
    generations, fitness = load_convergence()

    plt.figure(figsize=(10, 5))
    plt.plot(generations, fitness)
    plt.xlabel("Поколение")
    plt.ylabel("Лучший fitness")
    plt.title("Сходимость генетического программирования")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("convergence.png", dpi=300)
    plt.show()


def plot_predictions():
    x, actual, gp_prediction, baseline_prediction = (
        load_visualization_data()
    )

    plt.figure(figsize=(10, 6))

    plt.scatter(
        x,
        actual,
        label="Тестовые данные",
        alpha=0.7,
    )

    plt.plot(
        x,
        gp_prediction,
        label="Генетическое программирование",
        linewidth=2,
    )

    plt.plot(
        x,
        baseline_prediction,
        label="Линейная регрессия",
        linewidth=2,
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Сравнение моделей на тестовой выборке")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=300)
    plt.show()


def main():
    plot_convergence()
    plot_predictions()

    print("Графики сохранены:")
    print("convergence.png")
    print("model_comparison.png")


if __name__ == "__main__":
    main()
