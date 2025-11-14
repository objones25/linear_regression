#!/usr/bin/env python3
"""
Test script to verify the refactored LinearRegression API with modular components.
"""

import numpy as np
import warnings
from linear_regression import LinearRegression
from optimizers import SGDOptimizer, AdamOptimizer
from initializers import ZeroInitializer, XavierInitializer
from regularizers import L2Regularizer, NoRegularization

def test_constructor_patterns():
    """Test different constructor usage patterns."""
    print("=== Testing Constructor Patterns ===")

    # Pattern 1: Default constructor (all defaults)
    print("Test 1: Constructor with defaults")
    lr1 = LinearRegression()
    print(f"✅ Created model with defaults: fitted={lr1._is_fitted}")
    print(f"   Optimizer: {type(lr1.optimizer).__name__}")
    print(f"   Initializer: {type(lr1.initializer).__name__}")
    print(f"   Regularizer: {type(lr1.regularizer).__name__}")

    # Pattern 2: Custom components
    print("\nTest 2: Constructor with custom components")
    lr2 = LinearRegression(
        optimizer=AdamOptimizer(learning_rate=0.001),
        initializer=XavierInitializer(),
        regularizer=L2Regularizer(lambda_=0.01),
        max_iterations=500,
        tolerance=1e-7
    )
    print(f"✅ Created model with custom components")
    print(f"   Optimizer: {lr2.optimizer}")
    print(f"   Initializer: {lr2.initializer}")
    print(f"   Regularizer: {lr2.regularizer}")

    # Pattern 3: Gradient descent modes
    print("\nTest 3: Different gradient descent modes")
    lr_batch = LinearRegression(mode='batch')
    print(f"✅ Batch mode: {lr_batch.mode.value}, batch_size={lr_batch.batch_size}")

    lr_mini = LinearRegression(mode='mini_batch', batch_size=64)
    print(f"✅ Mini-batch mode: {lr_mini.mode.value}, batch_size={lr_mini.batch_size}")

    lr_sgd = LinearRegression(mode='stochastic')
    print(f"✅ Stochastic mode: {lr_sgd.mode.value}, batch_size={lr_sgd.batch_size}")

def test_fit_method():
    """Test the fit method functionality."""
    print("\n=== Testing Fit Method ===")

    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([3, 7, 11, 15])

    # Test fit method
    lr = LinearRegression()
    print(f"Before fit: fitted={lr._is_fitted}")

    result = lr.fit(X, y)
    print(f"After fit: fitted={lr._is_fitted}")
    print(f"✅ Fit method returns self: {result is lr}")
    print(f"   Coefficients initialized: {lr._coefficients is not None}")
    print(f"   Intercept initialized: {lr._intercept is not None}")
    print(f"   Coefficients shape: {lr._coefficients.shape}")
    print(f"   Coefficients value: {lr._coefficients}")

    # Test refitting with new data
    X_new = np.array([[2, 3], [4, 5]])
    y_new = np.array([5, 9])
    lr.fit(X_new, y_new)
    print(f"✅ Successfully refitted with new data")
    print(f"   New X shape: {lr.X.shape}, y shape: {lr.y.shape}")

def test_method_chaining():
    """Test method chaining capability."""
    print("\n=== Testing Method Chaining ===")

    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([3, 7, 11])

    # Test chaining fit -> train
    lr = LinearRegression(max_iterations=100)
    costs = lr.fit(X, y).train()
    print(f"✅ Chained fit() -> train(): {len(costs)} iterations")

    # Make prediction
    predictions = lr.predict(X)
    print(f"✅ Can predict after chained training: {predictions.shape}")

def test_flexible_methods():
    """Test methods with flexible data handling."""
    print("\n=== Testing Flexible Methods ===")

    # Setup training data
    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    y_train = np.array([3, 7, 11])

    # Setup validation data
    X_val = np.array([[2, 3], [4, 5]])
    y_val = np.array([5, 9])

    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Test calculate_cost with stored data
    print("Test: Cost with stored data")
    cost_stored = lr.calculate_cost()
    print(f"✅ Cost with stored data: {cost_stored:.4f}")

    # Test calculate_cost with new data
    print("\nTest: Cost with new data")
    cost_new = lr.calculate_cost(X_val, y_val)
    print(f"✅ Cost with validation data: {cost_new:.4f}")

    # Test gradient calculation
    print("\nTest: Gradient calculation")
    grad_int, grad_coef = lr.calculate_gradient()
    print(f"✅ Gradient - intercept: {grad_int:.4f}, coefficients: {grad_coef}")

    grad_int_val, grad_coef_val = lr.calculate_gradient(X_val, y_val)
    print(f"✅ Gradient on validation - intercept: {grad_int_val:.4f}, coefficients: {grad_coef_val}")

def test_predict_method():
    """Test the predict method."""
    print("\n=== Testing Predict Method ===")

    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    y_train = np.array([3, 7, 11])

    X_test = np.array([[2, 3], [4, 5], [6, 7]])

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr.train()

    # Test prediction
    predictions = lr.predict(X_test)
    print(f"✅ Predictions shape: {predictions.shape}")
    print(f"   Predictions: {predictions}")

    # Test prediction validation
    print("\nTest: Prediction with wrong feature count")
    X_wrong = np.array([[1, 2, 3]])  # 3 features instead of 2
    try:
        lr.predict(X_wrong)
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

def test_component_injection():
    """Test dependency injection of components."""
    print("\n=== Testing Component Injection ===")

    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([3, 7, 11, 15])

    # Test with different optimizers
    print("Test: Different optimizers")
    optimizers = [
        SGDOptimizer(learning_rate=0.01),
        AdamOptimizer(learning_rate=0.01)
    ]

    for opt in optimizers:
        lr = LinearRegression(optimizer=opt, max_iterations=100)
        lr.fit(X, y)
        costs = lr.train(verbose=False)
        print(f"✅ {type(opt).__name__}: converged in {len(costs)} iterations")

    # Test with different initializers
    print("\nTest: Different initializers")
    initializers = [
        ZeroInitializer(),
        XavierInitializer(seed=42)
    ]

    for init in initializers:
        lr = LinearRegression(initializer=init, max_iterations=50)
        lr.fit(X, y)
        print(f"✅ {type(init).__name__}: coefficients={lr._coefficients}")

    # Test with regularizers
    print("\nTest: Different regularizers")
    regularizers = [
        NoRegularization(),
        L2Regularizer(lambda_=0.1)
    ]

    for reg in regularizers:
        lr = LinearRegression(regularizer=reg, max_iterations=100)
        lr.fit(X, y)
        lr.train(verbose=False)
        final_cost = lr.calculate_cost()
        print(f"✅ {type(reg).__name__}: final cost={final_cost:.6f}")

def test_error_handling():
    """Test error handling in the API."""
    print("\n=== Testing Error Handling ===")

    # Test training without fitting
    print("Test: Training without fitting")
    lr = LinearRegression()
    try:
        lr.train()
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

    # Test predicting without fitting
    print("\nTest: Predicting without fitting")
    lr = LinearRegression()
    try:
        lr.predict(np.array([[1, 2]]))
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

    # Test cost calculation without fitting
    print("\nTest: Cost calculation without fitting")
    lr = LinearRegression()
    try:
        lr.calculate_cost()
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

def test_repr():
    """Test string representation of the model."""
    print("\n=== Testing __repr__ ===")

    lr = LinearRegression(
        optimizer=AdamOptimizer(learning_rate=0.001),
        regularizer=L2Regularizer(lambda_=0.01),
        mode='mini_batch',
        batch_size=32
    )

    print("Model representation:")
    print(lr)
    print("✅ __repr__ works correctly")

if __name__ == "__main__":
    print("Testing Refactored API")
    print("=" * 50)

    test_constructor_patterns()
    test_fit_method()
    test_method_chaining()
    test_flexible_methods()
    test_predict_method()
    test_component_injection()
    test_error_handling()
    test_repr()

    print("\n" + "=" * 50)
    print("All API tests completed!")
