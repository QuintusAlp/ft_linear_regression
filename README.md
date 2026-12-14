# Linear Regression

A Python implementation of linear regression using gradient descent to predict car prices based on mileage (km). This project demonstrates the fundamental concepts of machine learning by training a model to find the optimal parameters that minimize prediction errors.

## Project Overview

This project trains a linear regression model on a dataset containing car mileage and prices, then uses the trained model to make predictions. The implementation includes:
- **Data standardization** to normalize features
- **Gradient descent optimization** to find optimal parameters
- **Model serialization** to save trained parameters
- **Price prediction** for new car mileage values

## Mathematical Foundations of Linear Regression

Linear regression aims to find the best-fit line through a dataset by determining parameters that minimize the error between predicted and actual values.

### 1. **Hypothesis Function**

The linear regression model predicts values using:

$$h_\theta(x) = \theta_0 + \theta_1 \cdot x$$

Where:
- $h_\theta(x)$ is the predicted value
- $\theta_0$ is the intercept (bias term)
- $\theta_1$ is the slope (weight)
- $x$ is the input feature

**Explanation:** This is a simple linear equation where $\theta_0$ and $\theta_1$ are parameters we need to learn from the data.

### 2. **Cost Function (Mean Squared Error)**

To measure how well our model fits the data, we use the cost function:

$$J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})^2$$

Where:
- $m$ is the number of training examples
- $x^{(i)}$ is the $i$-th input feature
- $y^{(i)}$ is the $i$-th actual output
- $(h_\theta(x^{(i)}) - y^{(i)})$ is the error/residual for each sample

**Explanation:** The cost function calculates the average squared difference between our predictions and the actual values. Lower cost means better predictions.

### 3. **Gradient Descent - Parameter Updates**

Gradient descent iteratively updates the parameters to minimize the cost function:

$$\theta_0 := \theta_0 - \alpha \cdot \frac{\partial J}{\partial \theta_0}$$

$$\theta_1 := \theta_1 - \alpha \cdot \frac{\partial J}{\partial \theta_1}$$

Where:
- $\alpha$ (alpha) is the learning rate
- $\frac{\partial J}{\partial \theta_0}$ and $\frac{\partial J}{\partial \theta_1}$ are the partial derivatives (gradients)

The gradients are computed as:

$$\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})$$

$$\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)}) \cdot x^{(i)}$$

**Explanation:** These equations compute the direction and magnitude of parameter adjustments. We move in the direction opposite to the gradient to minimize error. The learning rate $\alpha$ controls step size—too large causes divergence, too small causes slow convergence.

### 4. **Standardization (Feature Normalization)**

Before training, features are standardized to improve gradient descent performance:

$$z = \frac{x - \mu}{\sigma}$$

Where:
- $x$ is the original value
- $\mu$ (mu) is the mean of the feature
- $\sigma$ (sigma) is the standard deviation

**Explanation:** Standardization scales features to have mean 0 and standard deviation 1, making gradient descent converge faster and more reliably.

### 5. **Parameter Denormalization**

After training on standardized data, parameters are converted back to the original scale:

$$\theta_1^{\text{final}} = \frac{\sigma_y}{\sigma_x} \cdot \theta_1^{\text{standardized}}$$

$$\theta_0^{\text{final}} = \mu_y + \sigma_y \cdot \theta_0^{\text{standardized}} - \theta_1^{\text{final}} \cdot \mu_x$$

**Explanation:** This conversion allows the model to make predictions on unnormalized input data, returning results in the original scale (e.g., actual prices in currency).

## Usage

This project uses [uv](https://docs.astral.sh/uv/). Install the dependencies with:

```bash
uv sync
```

Run the commands below from the repository root.

### Training the Model

```bash
PYTHONPATH=src uv run python -m trainning
```

This will:
1. Load training data from `data/data.csv`
2. Train the model using gradient descent
3. Save parameters to `theta.json`

### Making Predictions

```bash
PYTHONPATH=src uv run python -m prediction
```

### Visualizing the Model

```bash
PYTHONPATH=src uv run python -m graph
```

## Project Structure

```
.
├── src/
│   ├── trainning/      # Training module
│   ├── prediction/     # Prediction module
│   ├── graph/          # Visualization module
│   └── __init__.py
├── data/               # Training datasets
├── theta.json          # Saved model parameters
├── pyproject.toml      # Project configuration
├── uv.lock             # Locked dependency versions
└── README.md           # This file
```

## Dependencies

- **numpy** (≥2.4.2): Numerical computations
- **pandas** (≥3.0.1): Data manipulation and analysis
- **matplotlib** (≥3.10.8): Data visualization

## Implementation Details

The implementation uses:
- **Learning rate (α)**: 0.001
- **Iterations**: 5000
- **Optimization**: Batch gradient descent (all samples used per iteration)
- **Data scaling**: Standard scaling to mean 0, standard deviation 1

## Author

Quentin Alpesse
