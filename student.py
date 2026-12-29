"""Student Performance Prediction System."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_data.csv")
FEATURES = ["Attendance", "Marks", "Study_Hours"]
TARGET = "Final_Score"


def create_sample_data():
    """Make practice data (not real students)."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Attendance": rng.integers(50, 101, 100),
        "Marks": rng.integers(35, 101, 100),
        "Study_Hours": rng.integers(1, 9, 100),
    })
    score = (0.2 * df["Attendance"] + 0.6 * df["Marks"]
             + 2 * df["Study_Hours"] + rng.normal(0, 4, 100))
    df[TARGET] = score.clip(0, 100).round(1)
    df.to_csv(FILE, index=False)


def ask(label, high):
    while True:
        try:
            value = float(input(f"{label} (0-{high}): "))
            if 0 <= value <= high:
                return value
        except ValueError:
            pass
        print("Invalid input, try again.")


def main():
    if not os.path.exists(FILE):
        create_sample_data()
    df = pd.read_csv(FILE)
    df = df.fillna(df.median(numeric_only=True))  # handle missing values

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=1)
    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"R2 score: {r2_score(y_test, predicted):.2f}")
    print(f"Average error: {mean_absolute_error(y_test, predicted):.2f} marks")

    values = [ask("Attendance %", 100), ask("Previous marks", 100),
              ask("Study hours per day", 24)]
    result = model.predict(pd.DataFrame([values], columns=FEATURES))[0]
    result = min(max(result, 0), 100)
    print(f"Predicted final score: {result:.1f}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, name in zip(axes, FEATURES):
        axis.scatter(df[name], df[TARGET])
        axis.set_xlabel(name)
        axis.set_ylabel(TARGET)
    axes[3].scatter(y_test, predicted)
    axes[3].set_xlabel("Actual score")
    axes[3].set_ylabel("Predicted score")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(FILE), "charts.png"))
    plt.show()


if __name__ == "__main__":
    main()