import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import json


class Trainning():
    def __init__(self, data_path: str):
        self.data = pd.read_csv(data_path)

        self.X = self.standardisation(self.data['km'])
        self.Y = self.standardisation(self.data['price'])
        s_theta0, s_theta1 = self.gradient_descent(self.X, self.Y)
        mu_x = self.data['km'].mean()
        sigma_x = self.data['km'].std()

        mu_y = self.data['price'].mean()
        sigma_y = self.data['price'].std()

        self.theta1 = (sigma_y / sigma_x) * s_theta1
        self.theta0 = mu_y + sigma_y * s_theta0 - self.theta1 * mu_x

    def create_json(self):
        with open('theta.json', 'w') as file:
            data = {'theta0': self.theta0, 'theta1': self.theta1} 
            json.dump(data, file)

    def standardisation(self, x):
        mean = x.mean()

        variance = ((x - mean) ** 2).sum() / (len(x) - 1)

        std = math.sqrt(variance)

        s_data = (x - mean) / std
        return s_data

    def estimatePrice(self, theta0, theta1, km):
        return theta0 + theta1 * km

    def gradient_descent(self, X, Y):

        lr = 0.001
        theta0 = 0
        theta1 = 0
        m = len(X)

        for i in range(5000):

            predictions = self.estimatePrice(theta0, theta1, X)
            errors = predictions - Y

            grad0 = errors.sum() / m
            grad1 = (errors * X).sum() / m

            theta0 = theta0 - lr * grad0
            theta1 = theta1 - lr * grad1
            cost = (errors ** 2).mean()
            if i % 100 == 0: print(cost)
        return theta0, theta1


def main():
    t = Trainning("./data/data.csv")
    t.create_json()
    print("theta0: ", t.theta0, "theta1: ", t.theta1)


if __name__ == "__main__":
    main()
