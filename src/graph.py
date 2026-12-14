import matplotlib.pyplot as plt
import pandas as pd
from predict import load_theta_parameters


def main():
    data = pd.read_csv("./data/data.csv")
    x = data['km']
    y = data['price']

    plt.scatter(x, y, label="Data")

    theta0, theta1 = load_theta_parameters('theta.json')
    y_pred = theta0 + theta1 * x
    plt.plot(x, y_pred, color='red', label="Regression line")

    plt.xlabel("Kilometers")
    plt.ylabel("Price")
    plt.title("Linear Regression: Price vs Kilometers")

    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
