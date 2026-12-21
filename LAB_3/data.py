
import csv

import numpy as np

from config import (
    DATA_DIR,
    NUM_SAMPLES,
    NOISE_STD,
    SEED,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
    X_MAX,
    X_MIN,
)


def target_function(x):
    return x**3 - 0.5 * x**2 - x + 1


def generate_dataset():
    rng = np.random.default_rng(SEED)

    x = rng.uniform(X_MIN, X_MAX, NUM_SAMPLES)
    noise = rng.normal(0, NOISE_STD, NUM_SAMPLES)
    y = target_function(x) + noise

    indices = rng.permutation(NUM_SAMPLES)
    test_count = int(NUM_SAMPLES * TEST_SIZE)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    train_data = np.column_stack((x[train_indices], y[train_indices]))
    test_data = np.column_stack((x[test_indices], y[test_indices]))

    return train_data, test_data


def save_dataset(data, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["x", "y"])
        writer.writerows(data)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_data, test_data = generate_dataset()

    save_dataset(train_data, TRAIN_FILE)
    save_dataset(test_data, TEST_FILE)

    print(f"Обучающая выборка: {len(train_data)} объектов")
    print(f"Тестовая выборка: {len(test_data)} объектов")
    print(f"Общий размер: {len(train_data) + len(test_data)} объектов")
    print(f"Шум: нормальный, стандартное отклонение {NOISE_STD}")
    print(f"Seed: {SEED}")
    print(f"Файлы сохранены в: {DATA_DIR}")


if __name__ == "__main__":
    main()
