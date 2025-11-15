# Linear Regression from Scratch

A comprehensive, modular implementation of linear regression using gradient descent, built from scratch with NumPy. This project demonstrates fundamental machine learning concepts with production-quality validation, pluggable components, and comprehensive testing.

## Features

- **Pure NumPy Implementation**: No sklearn dependencies for core algorithm
- **Modular Architecture**: Pluggable optimizers, initializers, regularizers, scalers, and schedulers via dependency injection
- **Multiple Optimizers**: SGD, Momentum, and Adam with adaptive learning rates
- **Gradient Descent Variants**: Batch, mini-batch, and stochastic modes with automatic data shuffling
- **Regularization Support**: L1 (Lasso), L2 (Ridge), and Elastic Net regularization
- **Feature Scaling**: Standardization and min-max normalization for improved convergence
- **Learning Rate Scheduling**: Time-based, Step, Exponential, and Cosine annealing schedules
- **Gradient Clipping**: Prevents exploding gradients for training stability
- **Smart Weight Initialization**: Zero, Random, Xavier, and He initialization strategies
- **Comprehensive Validation**: Four-tier validation system (type, quality, shape, mathematical properties)
- **Flexible API**: Method chaining, compute on stored or new data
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

### Basic Usage

```python
import numpy as np
from linear_regression import LinearRegression

# Generate sample data
X = np.random.randn(100, 2)
y = 3 + 2*X[:, 0] + 1*X[:, 1] + np.random.randn(100) * 0.1

# Create and train model with defaults
model = LinearRegression()
model.fit(X, y)
costs = model.train(verbose=True)

# Make predictions
X_new = np.random.randn(10, 2)
predictions = model.predict(X_new)

print(f"Intercept: {model._intercept:.4f}")
print(f"Coefficients: {model._coefficients}")
```

### Advanced Usage with Custom Components

```python
from linear_regression import LinearRegression
from optimizers import AdamOptimizer
from initializers import XavierInitializer
from regularizers import L2Regularizer

# Create model with custom components
model = LinearRegression(
    optimizer=AdamOptimizer(learning_rate=0.001),
    initializer=XavierInitializer(),
    regularizer=L2Regularizer(lambda_=0.01),
    mode='mini_batch',
    batch_size=32,
    max_iterations=500
)

# Fit and train with method chaining
costs = model.fit(X, y).train(verbose=True)

# Make predictions
predictions = model.predict(X_new)
```

## API Reference

### LinearRegression Constructor

```python
LinearRegression(
    optimizer=None,              # Default: SGDOptimizer(learning_rate=0.01)
    initializer=None,            # Default: ZeroInitializer()
    regularizer=None,            # Default: NoRegularization()
    scaler=None,                 # Default: NoScaling()
    lr_scheduler=None,           # Default: ConstantLR (no decay)
    clip_gradient=None,          # Default: None (no clipping)
    max_iterations=1000,         # Maximum epochs/iterations
    tolerance=1e-6,              # Convergence threshold
    batch_size=None,             # Batch size (None for batch mode, 32 for mini-batch)
    mode='batch'                 # 'batch', 'mini_batch', or 'stochastic'
)
```

**Parameters:**

- `optimizer` (Optimizer): Optimization algorithm instance (SGDOptimizer, MomentumOptimizer, AdamOptimizer)
- `initializer` (WeightInitializer): Weight initialization strategy (ZeroInitializer, RandomInitializer, XavierInitializer, HeInitializer)
- `regularizer` (Regularizer): Regularization method (NoRegularization, L1Regularizer, L2Regularizer, ElasticNetRegularizer)
- `scaler` (FeatureScaler): Feature scaling strategy (NoScaling, StandardScaler, MinMaxScaler)
- `lr_scheduler` (LearningRateScheduler): Learning rate schedule (ConstantLR, TimeBasedDecay, StepDecay, ExponentialDecay, CosineAnnealingLR)
- `clip_gradient` (float, optional): Maximum gradient norm for clipping (None for no clipping)
- `max_iterations` (int): Maximum training iterations (for batch) or epochs (for mini-batch/stochastic)
- `tolerance` (float): Convergence threshold for early stopping
- `batch_size` (int, optional): Batch size for mini-batch gradient descent
- `mode` (str or GradientDescentMode): Training mode - 'batch', 'mini_batch', or 'stochastic'

### Methods

**`fit(X, y)`**

- Validates and stores training data using comprehensive DataValidator
- Applies feature scaling if configured (fits scaler and transforms data)
- Initializes weights using the specified initializer
- Initializes optimizer state
- Returns self for method chaining

**`train(verbose=False)`**

- Runs gradient descent optimization according to the selected mode
- For mini-batch and stochastic modes, shuffles data each epoch
- Applies regularization penalties during training
- Returns list of cost values per epoch/iteration
- Stops on convergence or when max_iterations reached

**`predict(X)`**

- Makes predictions on new data
- Validates input features and checks dimensionality
- Applies the same feature scaling used during training
- Returns predictions as 1D array

**`calculate_cost(X=None, y=None)`**

- Computes MSE cost: (1/2) \* mean((predictions - y)²) + regularization penalty
- Uses stored training data if X, y not provided
- Can evaluate cost on validation data if X, y provided

**`calculate_gradient(X=None, y=None)`**

- Computes gradients for intercept and coefficients including regularization
- Uses stored training data if X, y not provided
- Returns tuple: (gradient_intercept, gradient_coefficients)

**`update_coefficients()`**

- Updates model parameters using the configured optimizer
- Called internally during training
- Returns tuple: (new_intercept, new_coefficients)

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

## Example Usage

Run `main.py` to see 10 comprehensive examples demonstrating all features:

```bash
python main.py
```

**Examples included:**

1. **Basic Usage** - Default settings with zero initialization and SGD
2. **Adam + L2 Regularization** - Advanced optimizer with Ridge regularization
3. **Mini-Batch Training** - Momentum optimizer with batch_size=32
4. **Optimizer Comparison** - Side-by-side comparison of SGD, Momentum, and Adam
5. **Regularization Comparison** - None, L2, L1, and Elastic Net on high-dimensional data
6. **Initialization Strategies** - Comparing Zero, Xavier, and He initialization
7. **Stochastic Gradient Descent** - Single sample updates (batch_size=1)
8. **Feature Scaling** - Demonstrating StandardScaler and MinMaxScaler on poorly scaled data
9. **Learning Rate Scheduling** - Comparing Constant, Time-based, Step, and Exponential decay
10. **Gradient Clipping** - Comparing training with and without gradient clipping on large-scale features

The script also generates comparison plots showing convergence curves.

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

# Test feature scaling
python test_feature_scaling.py

# Test LR scheduling and gradient clipping
python test_lr_scheduling_and_clipping.py
```

## Modular Components

### Optimizers (`optimizers.py`)

All optimizers manage their own learning rates and state.

- **SGDOptimizer(learning_rate=0.01)**: Vanilla stochastic gradient descent
- **MomentumOptimizer(learning_rate=0.01, momentum=0.9)**: SGD with momentum for faster convergence
- **AdamOptimizer(learning_rate=0.001, beta1=0.9, beta2=0.999)**: Adaptive moment estimation with bias correction

### Initializers (`initializers.py`)

Weight initialization strategies for improved training.

- **ZeroInitializer()**: Initialize all weights to zero (default)
- **RandomInitializer(scale=0.01, seed=None)**: Small random values
- **XavierInitializer(seed=None)**: Xavier/Glorot initialization for balanced gradient flow
- **HeInitializer(seed=None)**: He/Kaiming initialization optimized for ReLU activations

### Regularizers (`regularizers.py`)

Regularization methods to prevent overfitting.

- **NoRegularization()**: No regularization penalty (default)
- **L1Regularizer(lambda\_=0.01)**: L1/Lasso regularization for feature selection
- **L2Regularizer(lambda\_=0.01)**: L2/Ridge regularization for weight decay
- **ElasticNetRegularizer(lambda\_=0.01, l1_ratio=0.5)**: Combination of L1 and L2

### Scalers (`scalers.py`)

Feature scaling strategies for improved convergence.

- **NoScaling()**: No feature scaling (default)
- **StandardScaler()**: Standardization (zero mean, unit variance)
- **MinMaxScaler(feature_range=(0, 1))**: Scale features to a specified range

### Schedulers (`schedulers.py`)

Learning rate scheduling strategies for adaptive training.

- **ConstantLR(initial_learning_rate)**: Constant learning rate (no decay, default)
- **TimeBasedDecay(initial_learning_rate, decay=0.01)**: Time-based decay: lr = lr0 / (1 + decay \* iteration)
- **StepDecay(initial_learning_rate, step_size=100, drop_rate=0.5)**: Step-based decay at fixed intervals
- **ExponentialDecay(initial_learning_rate, decay=0.01)**: Exponential decay: lr = lr0 _ exp(-decay _ iteration)
- **CosineAnnealingLR(initial_learning_rate, T_max, eta_min=0.0)**: Cosine annealing with smooth decay

### Validation (`validation.py`)

Comprehensive data validation through `DataValidator` class with static methods:

- **validate_and_convert(X, y)**: Type checking and conversion to numpy arrays
- **validate_data_quality(X, y)**: Check for NaN, infinity, empty arrays
- **validate_shapes(X, y)**: Ensure correct dimensionality and matching sample counts
- **validate_mathematical_properties(X)**: Warn about rank deficiency, condition number
- **validate_statistical_properties(X, y)**: Warn about overfitting risks
- **validate_all(X, y)**: Run all validation checks

## Project Structure

```
linear_regression/
├── linear_regression.py                   # Core LinearRegression class with dependency injection
├── optimizers.py                           # Optimizer implementations (SGD, Momentum, Adam)
├── initializers.py                         # Weight initialization strategies
├── regularizers.py                         # Regularization methods (L1, L2, Elastic Net)
├── scalers.py                              # Feature scaling (Standard, MinMax)
├── schedulers.py                           # Learning rate scheduling strategies
├── validation.py                           # DataValidator with comprehensive checks
├── main.py                                 # Example usage with 10 demonstrations
├── test_cost_function.py                   # Cost calculation tests
├── test_train_method.py                    # Training workflow tests
├── test_refactored_api.py                  # API behavior tests
├── test_validation.py                      # Validation system tests
├── test_feature_scaling.py                 # Feature scaling tests
├── test_lr_scheduling_and_clipping.py      # LR scheduling and gradient clipping tests
├── pyproject.toml                          # Project configuration
└── README.md                               # This file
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

### Already Implemented ✓

The following advanced features are already built into this implementation:

- **Gradient Descent Variants** ✓: Batch, mini-batch, and stochastic modes with automatic data shuffling
- **Regularization** ✓: L1 (Lasso), L2 (Ridge), and Elastic Net with configurable strength
- **Advanced Optimizers** ✓: SGD, Momentum, and Adam with adaptive learning rates
- **Weight Initialization** ✓: Zero, Random, Xavier, and He initialization strategies
- **Feature Scaling** ✓: StandardScaler and MinMaxScaler for improved convergence
- **Learning Rate Scheduling** ✓: Time-based, Step, Exponential, and Cosine annealing schedules
- **Gradient Clipping** ✓: Clipping by global norm for training stability
- **Modular Architecture** ✓: Dependency injection for all major components

### Additional Enhancements to Explore

Practical improvements you can still add to the core algorithm:

---

## 1. Early Stopping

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

## 2. Polynomial Features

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

## 3. Warm Restarts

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

The following enhancements are recommended in order of implementation difficulty:

**Intermediate:**

1. Early stopping with validation split
2. Polynomial features for non-linear modeling

**Advanced:**

3. Warm restarts for better optimization

---

## Testing Your Enhancements

For each enhancement, create a test comparing:

- Training time
- Final cost
- Generalization (train vs test performance)
- Convergence speed (iterations to convergence)

Example test structure using the modular API:

```python
import time
from linear_regression import LinearRegression
from optimizers import SGDOptimizer, MomentumOptimizer, AdamOptimizer

# Compare different configurations
models = {
    'batch': LinearRegression(mode='batch'),
    'mini-batch': LinearRegression(
        optimizer=MomentumOptimizer(learning_rate=0.01),
        mode='mini_batch',
        batch_size=32
    ),
    'adam': LinearRegression(
        optimizer=AdamOptimizer(learning_rate=0.001),
        mode='batch'
    )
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
