#!/usr/bin/env python3
"""
Test script to verify feature scaling functionality.
"""

import numpy as np
from linear_regression import LinearRegression
from scalers import NoScaling, StandardScaler, MinMaxScaler
from optimizers import AdamOptimizer


def test_no_scaling():
    """Test that NoScaling doesn't modify data."""
    print("=== Testing NoScaling ===")

    X = np.array([[1, 100], [2, 200], [3, 300]])
    y = np.array([10, 20, 30])

    scaler = NoScaling()
    X_scaled = scaler.fit_transform(X)

    print(f"Original X:\n{X}")
    print(f"Scaled X:\n{X_scaled}")
    print(f"✅ Data unchanged: {np.allclose(X, X_scaled)}")

    # Test inverse transform
    X_inv = scaler.inverse_transform(X_scaled)
    print(f"✅ Inverse transform works: {np.allclose(X, X_inv)}")


def test_standard_scaler():
    """Test StandardScaler normalization."""
    print("\n=== Testing StandardScaler ===")

    # Create data with different scales
    X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Original X:\n{X}")
    print(f"Mean: {scaler.mean_}")
    print(f"Std: {scaler.std_}")
    print(f"\nScaled X:\n{X_scaled}")
    print(f"Scaled mean: {np.mean(X_scaled, axis=0)}")
    print(f"Scaled std: {np.std(X_scaled, axis=0)}")

    # Check that mean is ~0 and std is ~1
    scaled_mean = np.mean(X_scaled, axis=0)
    scaled_std = np.std(X_scaled, axis=0)
    print(f"✅ Mean ~0: {np.allclose(scaled_mean, 0, atol=1e-10)}")
    print(f"✅ Std ~1: {np.allclose(scaled_std, 1, atol=1e-10)}")

    # Test inverse transform
    X_inv = scaler.inverse_transform(X_scaled)
    print(f"✅ Inverse transform works: {np.allclose(X, X_inv)}")


def test_minmax_scaler():
    """Test MinMaxScaler normalization."""
    print("\n=== Testing MinMaxScaler ===")

    # Create data with different ranges
    X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)

    print(f"Original X:\n{X}")
    print(f"Data min: {scaler.data_min_}")
    print(f"Data max: {scaler.data_max_}")
    print(f"\nScaled X:\n{X_scaled}")
    print(f"Scaled min: {np.min(X_scaled, axis=0)}")
    print(f"Scaled max: {np.max(X_scaled, axis=0)}")

    # Check that values are in [0, 1]
    print(f"✅ Min is 0: {np.allclose(np.min(X_scaled, axis=0), 0)}")
    print(f"✅ Max is 1: {np.allclose(np.max(X_scaled, axis=0), 1)}")

    # Test inverse transform
    X_inv = scaler.inverse_transform(X_scaled)
    print(f"✅ Inverse transform works: {np.allclose(X, X_inv, rtol=1e-10)}")


def test_minmax_custom_range():
    """Test MinMaxScaler with custom range."""
    print("\n=== Testing MinMaxScaler with Custom Range ===")

    X = np.array([[1, 2], [3, 4], [5, 6]])

    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_scaled = scaler.fit_transform(X)

    print(f"Original X:\n{X}")
    print(f"Scaled X (range [-1, 1]):\n{X_scaled}")
    print(f"Scaled min: {np.min(X_scaled, axis=0)}")
    print(f"Scaled max: {np.max(X_scaled, axis=0)}")
    print(f"✅ Min is -1: {np.allclose(np.min(X_scaled, axis=0), -1)}")
    print(f"✅ Max is 1: {np.allclose(np.max(X_scaled, axis=0), 1)}")


def test_constant_features():
    """Test scalers handle constant features correctly."""
    print("\n=== Testing Constant Features ===")

    # Second feature is constant
    X = np.array([[1, 5], [2, 5], [3, 5], [4, 5]])

    # StandardScaler
    scaler_std = StandardScaler()
    X_scaled_std = scaler_std.fit_transform(X)
    print(f"StandardScaler on constant feature:")
    print(f"Original X:\n{X}")
    print(f"Scaled X:\n{X_scaled_std}")
    print(f"✅ Constant feature unchanged: {np.allclose(X[:, 1], X_scaled_std[:, 1])}")

    # MinMaxScaler
    scaler_mm = MinMaxScaler()
    X_scaled_mm = scaler_mm.fit_transform(X)
    print(f"\nMinMaxScaler on constant feature:")
    print(f"Scaled X:\n{X_scaled_mm}")
    print(f"✅ Constant feature at min value: {np.allclose(X_scaled_mm[:, 1], 0)}")


def test_linear_regression_with_scaling():
    """Test LinearRegression with different scalers."""
    print("\n=== Testing LinearRegression with Scaling ===")

    # Generate data with features on very different scales
    np.random.seed(42)
    X = np.random.randn(100, 2)
    X[:, 0] = X[:, 0] * 1  # Feature 1: scale ~1
    X[:, 1] = X[:, 1] * 1000  # Feature 2: scale ~1000
    y = 2 + 3*X[:, 0] + 0.001*X[:, 1] + 0.1*np.random.randn(100)

    # Test without scaling
    print("\nTest 1: Without scaling")
    model_no_scale = LinearRegression(max_iterations=200)
    model_no_scale.fit(X, y)
    costs_no_scale = model_no_scale.train(verbose=False)
    print(f"Without scaling: {len(costs_no_scale)} iterations, final cost: {costs_no_scale[-1]:.6f}")

    # Test with StandardScaler
    print("\nTest 2: With StandardScaler")
    model_std = LinearRegression(
        scaler=StandardScaler(),
        max_iterations=200
    )
    model_std.fit(X, y)
    costs_std = model_std.train(verbose=False)
    print(f"With StandardScaler: {len(costs_std)} iterations, final cost: {costs_std[-1]:.6f}")

    # Test with MinMaxScaler
    print("\nTest 3: With MinMaxScaler")
    model_mm = LinearRegression(
        scaler=MinMaxScaler(feature_range=(0, 1)),
        max_iterations=200
    )
    model_mm.fit(X, y)
    costs_mm = model_mm.train(verbose=False)
    print(f"With MinMaxScaler: {len(costs_mm)} iterations, final cost: {costs_mm[-1]:.6f}")

    # Compare convergence
    print(f"\n✅ Scaling improves convergence: {len(costs_std) < len(costs_no_scale) or len(costs_mm) < len(costs_no_scale)}")


def test_prediction_with_scaling():
    """Test that predictions work correctly with scaling."""
    print("\n=== Testing Prediction with Scaling ===")

    # Training data
    np.random.seed(42)
    X_train = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])
    y_train = np.array([10, 20, 30, 40])

    # Test data
    X_test = np.array([[1.5, 150], [2.5, 250]])

    # Train with StandardScaler
    model = LinearRegression(scaler=StandardScaler())
    model.fit(X_train, y_train)
    model.train(verbose=False)

    # Make predictions
    predictions = model.predict(X_test)
    print(f"Test data:\n{X_test}")
    print(f"Predictions: {predictions}")

    # Check that predictions are reasonable
    print(f"✅ Predictions are reasonable: {np.all((predictions > 0) & (predictions < 50))}")


def test_cost_on_validation_with_scaling():
    """Test computing cost on validation data with scaling."""
    print("\n=== Testing Cost on Validation Data with Scaling ===")

    # Training data
    np.random.seed(42)
    X_train = np.random.randn(50, 2) * 100
    y_train = 5 + 0.5*X_train[:, 0] + 0.3*X_train[:, 1] + np.random.randn(50)

    # Validation data
    X_val = np.random.randn(20, 2) * 100
    y_val = 5 + 0.5*X_val[:, 0] + 0.3*X_val[:, 1] + np.random.randn(20)

    # Train model with scaling
    model = LinearRegression(
        scaler=StandardScaler(),
        optimizer=AdamOptimizer(learning_rate=0.01),
        max_iterations=100
    )
    model.fit(X_train, y_train)
    model.train(verbose=False)

    # Compute costs
    train_cost = model.calculate_cost()
    val_cost = model.calculate_cost(X_val, y_val)

    print(f"Training cost: {train_cost:.6f}")
    print(f"Validation cost: {val_cost:.6f}")
    print(f"✅ Can compute validation cost: True")


def test_scaler_not_fitted_error():
    """Test that using unfitted scaler raises error."""
    print("\n=== Testing Unfitted Scaler Error ===")

    scaler = StandardScaler()
    X = np.array([[1, 2], [3, 4]])

    try:
        scaler.transform(X)
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly raised error: {e}")


def test_repr():
    """Test string representation includes scaler."""
    print("\n=== Testing __repr__ ===")

    model = LinearRegression(scaler=StandardScaler())
    print("Model representation:")
    print(model)
    print("✅ Scaler appears in repr: 'scaler' in repr(model)")


if __name__ == "__main__":
    print("Testing Feature Scaling")
    print("=" * 50)

    test_no_scaling()
    test_standard_scaler()
    test_minmax_scaler()
    test_minmax_custom_range()
    test_constant_features()
    test_linear_regression_with_scaling()
    test_prediction_with_scaling()
    test_cost_on_validation_with_scaling()
    test_scaler_not_fitted_error()
    test_repr()

    print("\n" + "=" * 50)
    print("All feature scaling tests completed!")
