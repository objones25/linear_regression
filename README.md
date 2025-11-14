# Linear Regression from Scratch

A comprehensive implementation of linear regression using gradient descent, built from scratch with NumPy. This project demonstrates fundamental machine learning concepts with production-quality validation and comprehensive testing.

## Features

- **Pure NumPy Implementation**: No sklearn dependencies for core algorithm
- **Gradient Descent Optimization**: Configurable learning rate, convergence detection
- **Comprehensive Validation**: Four-tier validation system (type, quality, shape, mathematical properties)
- **Flexible API**: Fit during initialization or separately, compute on stored or new data
- **Extensive Test Suite**: 100+ test cases covering edge cases and workflows
- **Visualization Support**: Training cost curves with matplotlib

## Installation

This project uses `uv` for dependency management. If you don't have it:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync
```

Or use pip:

```bash
pip install numpy matplotlib
```

## Quick Start

```python
import numpy as np
from linear_regression import LinearRegression

# Generate sample data
X = np.random.randn(100, 2)
y = 3 + 2*X[:, 0] + 1*X[:, 1] + np.random.randn(100) * 0.1

# Create and train model
model = LinearRegression(learning_rate=0.01, max_iterations=1000)
model.fit(X, y)
costs = model.train(verbose=True)

# Make predictions
X_new = np.random.randn(10, 2)
predictions = model.predict(X_new)

print(f"Intercept: {model._intercept:.4f}")
print(f"Coefficients: {model._coefficients}")
```

## API Reference

### Constructor

```python
LinearRegression(X=None, y=None, learning_rate=0.01, max_iterations=1000, tolerance=1e-6)
```

**Parameters:**

- `X` (ndarray): Training features (n_samples, n_features)
- `y` (ndarray): Training targets (n_samples,)
- `learning_rate` (float): Step size for gradient descent
- `max_iterations` (int): Maximum training iterations
- `tolerance` (float): Convergence threshold

### Methods

**`fit(X, y)`**

- Validates and stores training data
- Initializes coefficients to zero
- Returns self for method chaining

**`train(verbose=False)`**

- Runs gradient descent optimization
- Returns list of cost values per iteration
- Stops on convergence or max iterations

**`predict(X)`**

- Makes predictions on new data
- Returns predictions as 1D array

**`calculate_cost(X=None, y=None)`**

- Computes MSE cost: (1/2) \* mean((predictions - y)²)
- Uses stored data if X, y not provided

**`calculate_gradient(X=None, y=None)`**

- Computes gradients for intercept and coefficients
- Returns (gradient_intercept, gradient_coefficients)

## Validation Features

The implementation includes comprehensive validation:

### Critical Validations (Errors)

- Empty arrays
- NaN or infinite values
- Incompatible shapes (X must be 2D, y must be 1D)
- Mismatched sample counts

### Advisory Validations (Warnings)

- Rank deficiency in feature matrix
- Zero-variance features (constants)
- High condition numbers (numerical instability)
- More features than samples (overfitting risk)
- Large datasets (memory warnings)

## Testing

Run the comprehensive test suite:

```bash
# Test cost function
python test_cost_function.py

# Test training workflow
python test_train_method.py

# Test API behavior
python test_refactored_api.py

# Test validation system
python test_validation.py
```

## Project Structure

```
linear_regression/
├── linear_regression.py      # Core implementation
├── main.py                    # Entry point
├── test_cost_function.py      # Cost calculation tests
├── test_train_method.py       # Training workflow tests
├── test_refactored_api.py     # API behavior tests
├── test_validation.py         # Validation system tests
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## Mathematics

### Cost Function (MSE)

```
J(θ) = (1/2m) Σ(h(x^(i)) - y^(i))²
```

### Gradient Descent Update

```
θ_j := θ_j - α * (1/m) Σ(h(x^(i)) - y^(i)) * x_j^(i)
```

Where:

- `h(x) = θ_0 + θ_1*x_1 + ... + θ_n*x_n` (hypothesis)
- `α` is the learning rate
- `m` is the number of training examples

## Requirements

- Python >= 3.13
- NumPy >= 2.3.4
- Matplotlib >= 3.10.7 (for visualization)

## License

This is an educational project - feel free to use and modify as needed.

## Implementation Enhancements

Practical improvements you can add to the core algorithm:

---

## 1. Gradient Descent Variants

### Mini-Batch Gradient Descent

**What to add:**

```python
def __init__(self, ..., batch_size=32, optimizer='batch'):
    self.batch_size = batch_size  # None for batch, 1 for SGD, N for mini-batch
    self.optimizer = optimizer  # 'batch', 'sgd', 'mini-batch'
```

**Key changes:**

- Modify `train()` to process data in batches
- Shuffle data each epoch for SGD/mini-batch
- Update gradients per batch instead of entire dataset

**Benefits:**

- Faster convergence for large datasets
- Better generalization (noise helps escape local minima)
- Memory efficient

---

## 2. Regularization

### Ridge (L2) and Lasso (L1)

**What to add:**

```python
def __init__(self, ..., regularization=None, lambda_=0.01):
    self.regularization = regularization  # None, 'l1', 'l2', 'elastic'
    self.lambda_ = lambda_  # Regularization strength
```

**Key changes:**

- Modify `calculate_cost()`: Add `(λ/2) * ||θ||²` for Ridge
- Modify `calculate_gradient()`: Add `λ * θ` to gradient for Ridge
- For Lasso: Add `λ * sign(θ)` to gradient

**Benefits:**

- Prevents overfitting
- Feature selection (L1 drives coefficients to zero)
- Better performance on high-dimensional data

---

## 3. Advanced Optimizers

### Momentum

**What to add:**

```python
def __init__(self, ..., momentum=0.9):
    self.momentum = momentum
    self.velocity_coef = None  # Initialize in fit()
    self.velocity_intercept = None
```

**Key changes:**

- In `update_coefficients()`:
  ```python
  self.velocity_coef = momentum * self.velocity_coef + learning_rate * grad_coef
  self.coefficients -= self.velocity_coef
  ```

**Benefits:**

- Faster convergence
- Dampens oscillations
- Helps escape shallow local minima

### Adam (Adaptive Moment Estimation)

**What to add:**

```python
def __init__(self, ..., beta1=0.9, beta2=0.999, epsilon=1e-8):
    self.beta1 = beta1  # First moment decay
    self.beta2 = beta2  # Second moment decay
    self.epsilon = epsilon
    self.m_coef = None  # First moment
    self.v_coef = None  # Second moment
    self.t = 0  # Time step
```

**Key changes:**

- Track first moment (momentum) and second moment (RMSProp)
- Bias-corrected updates: `m_hat = m / (1 - beta1^t)`
- Adaptive learning rate per parameter

**Benefits:**

- Best general-purpose optimizer
- Works well with sparse gradients
- Less sensitive to learning rate choice

---

## 4. Learning Rate Schedules

### Time-Based Decay

**What to add:**

```python
def __init__(self, ..., lr_schedule='constant', lr_decay=0.01):
    self.lr_schedule = lr_schedule  # 'constant', 'time', 'step', 'exponential'
    self.lr_decay = lr_decay
    self.initial_learning_rate = learning_rate
```

**Key changes:**

- In `train()`: Update learning rate each iteration
  ```python
  # Time-based: lr = lr0 / (1 + decay * epoch)
  # Step: lr = lr0 * drop_rate^floor(epoch / epochs_drop)
  # Exponential: lr = lr0 * exp(-decay * epoch)
  ```

**Benefits:**

- Start with large steps, refine with small steps
- Better convergence to optimum
- Prevents overshooting near convergence

---

## 5. Weight Initialization Strategies

### Smart Initialization

**What to add:**

```python
def __init__(self, ..., init_method='zeros'):
    self.init_method = init_method  # 'zeros', 'random', 'xavier', 'he'
```

**Key changes:**

- Modify `_initialize_coefficients()`:
  ```python
  if init_method == 'random':
      self.coefficients = np.random.randn(n_features) * 0.01
  elif init_method == 'xavier':
      self.coefficients = np.random.randn(n_features) * np.sqrt(1/n_features)
  elif init_method == 'he':
      self.coefficients = np.random.randn(n_features) * np.sqrt(2/n_features)
  ```

**Benefits:**

- Faster convergence
- Avoids symmetry breaking issues
- Better gradient flow

---

## 6. Feature Scaling (Built-in)

### Automatic Normalization

**What to add:**

```python
def __init__(self, ..., normalize=True, scaler='standard'):
    self.normalize = normalize
    self.scaler = scaler  # 'standard', 'minmax'
    self.feature_mean_ = None
    self.feature_std_ = None
    self.feature_min_ = None
    self.feature_max_ = None
```

**Key changes:**

- In `fit()`: Compute and store scaling parameters
- Scale X before training
- In `predict()`: Apply same scaling to new data

**Benefits:**

- Faster convergence (features on same scale)
- Numerically stable
- Better performance with different feature magnitudes

---

## 7. Early Stopping

### Validation-Based Stopping

**What to add:**

```python
def train(self, ..., validation_split=0.2, patience=10):
    # Split data into train/validation
    # Stop if validation cost doesn't improve for 'patience' iterations
```

**Key changes:**

- Track validation cost separately
- Stop training if no improvement for N iterations
- Restore best weights

**Benefits:**

- Prevents overfitting
- Saves computation time
- Better generalization

---

## 8. Polynomial Features

### Automatic Feature Engineering

**What to add:**

```python
def __init__(self, ..., polynomial_degree=1):
    self.polynomial_degree = polynomial_degree

def _create_polynomial_features(self, X):
    # Generate [x1, x2, x1², x1*x2, x2²] etc.
    from itertools import combinations_with_replacement
    # ... implementation
```

**Key changes:**

- Transform features before training
- Store transformation for predict()

**Benefits:**

- Model non-linear relationships
- More expressive model
- No need to manually engineer features

---

## 9. Gradient Clipping

### Prevent Exploding Gradients

**What to add:**

```python
def __init__(self, ..., clip_gradient=None):
    self.clip_gradient = clip_gradient  # Max gradient norm
```

**Key changes:**

- In `update_coefficients()`:
  ```python
  grad_norm = np.linalg.norm(gradient)
  if clip_gradient and grad_norm > clip_gradient:
      gradient = gradient * (clip_gradient / grad_norm)
  ```

**Benefits:**

- Training stability
- Prevents divergence
- Useful for poorly scaled data

---

## 10. Warm Restarts

### Restart Learning Rate Periodically

**What to add:**

```python
def __init__(self, ..., restart_period=100, restart_mult=2):
    self.restart_period = restart_period
    self.restart_mult = restart_mult
```

**Key changes:**

- Reset learning rate to initial value every N iterations
- Multiply restart period by factor each restart

**Benefits:**

- Escape local minima
- Explore loss landscape better
- Often finds better solutions

---

## Implementation Priority

**Start here (Beginner):**

1. Mini-batch gradient descent
2. Ridge regularization (L2)
3. Learning rate decay
4. Feature scaling

**Next level (Intermediate):** 5. Momentum optimizer 6. Early stopping 7. Lasso regularization (L1) 8. Polynomial features

**Advanced:** 9. Adam optimizer 10. Gradient clipping 11. Warm restarts 12. Custom initialization strategies

---

## Testing Your Enhancements

For each enhancement, create a test comparing:

- Training time
- Final cost
- Generalization (train vs test performance)
- Convergence speed (iterations to convergence)

Example test structure:

```python
# Test mini-batch vs batch
models = {
    'batch': LinearRegression(optimizer='batch'),
    'mini-batch': LinearRegression(optimizer='mini-batch', batch_size=32),
    'sgd': LinearRegression(optimizer='sgd')
}

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    costs = model.train()
    elapsed = time.time() - start

    print(f"{name}: {len(costs)} iterations, {elapsed:.2f}s, "
          f"final cost: {costs[-1]:.6f}")
```

---

## Learning Resources

- **Optimization**: CS231n Stanford lecture notes
- **Adam paper**: "Adam: A Method for Stochastic Optimization" - Kingma & Ba
- **Regularization**: "Deep Learning" book - Goodfellow et al., Chapter 7
- **Initialization**: "Understanding the difficulty of training deep feedforward neural networks" - Glorot & Bengio
