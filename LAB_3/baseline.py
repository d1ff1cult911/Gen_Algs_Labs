
import numpy as np


class LinearRegressionBaseline:
    def __init__(self):
        self.coefficients = None

    def fit(self, x, y):
        self.coefficients = np.polyfit(x, y, deg=1)
        return self

    def predict(self, x):
        if self.coefficients is None:
            raise RuntimeError("Модель ещё не обучена.")

        return np.polyval(self.coefficients, x)

    def mae(self, x, y):
        predictions = self.predict(x)
        return float(np.mean(np.abs(np.asarray(y) - predictions)))

    def __str__(self):
        if self.coefficients is None:
            return "Линейная регрессия не обучена"

        slope, intercept = self.coefficients
        return f"y = {slope:.4f} * x + {intercept:.4f}"
