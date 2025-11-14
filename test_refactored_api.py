#!/usr/bin/env python3
"""
Test script to verify the refactored LinearRegression API with flexible data handling.
"""

import numpy as np
import warnings
from linear_regression import LinearRegression

def test_constructor_patterns():
    """Test different constructor usage patterns."""
    print("=== Testing Constructor Patterns ===")
    
    # Pattern 1: No data in constructor
    print("Test 1: Constructor without data")
    lr1 = LinearRegression(learning_rate=0.01)
    print(f"✅ Created model without data: fitted={lr1._is_fitted}")
    
    # Pattern 2: Data in constructor (backward compatibility)
    print("\nTest 2: Constructor with data (backward compatibility)")
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([3, 7, 11])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr2 = LinearRegression(X, y, learning_rate=0.02)
        print(f"✅ Created model with data: fitted={lr2._is_fitted}")
        print(f"   Stored X shape: {lr2.X.shape}, y shape: {lr2.y.shape}")
        if w:
            print(f"   Warnings: {len(w)}")
    
    # Pattern 3: Invalid partial data
    print("\nTest 3: Invalid partial data")
    try:
        lr3 = LinearRegression(X=X)  # Only X, no y
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

def test_fit_method():
    """Test the fit method functionality."""
    print("\n=== Testing Fit Method ===")
    
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([3, 7, 11, 15])
    
    # Test fit method
    lr = LinearRegression(learning_rate=0.01)
    print(f"Before fit: fitted={lr._is_fitted}")
    
    result = lr.fit(X, y)
    print(f"After fit: fitted={lr._is_fitted}")
    print(f"✅ Fit method returns self: {result is lr}")
    print(f"   Coefficients initialized: {lr._coefficients is not None}")
    print(f"   Intercept initialized: {lr._intercept is not None}")
    
    # Test refitting with new data
    X_new = np.array([[2, 3], [4, 5]])
    y_new = np.array([5, 9])
    lr.fit(X_new, y_new)
    print(f"✅ Successfully refitted with new data")
    print(f"   New X shape: {lr.X.shape}, y shape: {lr.y.shape}")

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
    
    # Create simple linear data: y = 1 + 2*x1 + 3*x2
    X_train = np.array([[1, 1], [2, 2], [3, 3]])
    y_train = np.array([6, 12, 18])  # 1 + 2*1 + 3*1 = 6, etc.
    
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    
    # Set known coefficients for testing
    lr._intercept = 1.0
    lr._coefficients = np.array([2.0, 3.0])
    
    # Test predictions
    X_test = np.array([[4, 4], [5, 5]])
    predictions = lr.predict(X_test)
    expected = np.array([24, 30])  # 1 + 2*4 + 3*4 = 24, 1 + 2*5 + 3*5 = 30
    
    print(f"Predictions: {predictions}")
    print(f"Expected: {expected}")
    print(f"✅ Predictions match expected: {np.allclose(predictions, expected)}")
    
    # Test prediction with wrong number of features
    print("\nTest: Wrong number of features")
    try:
        X_wrong = np.array([[1, 2, 3]])  # 3 features instead of 2
        lr.predict(X_wrong)
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

def test_error_handling():
    """Test error handling for unfitted models."""
    print("\n=== Testing Error Handling ===")
    
    lr = LinearRegression()
    
    # Test methods on unfitted model
    methods_to_test = [
        ("calculate_cost", lambda: lr.calculate_cost()),
        ("calculate_gradient", lambda: lr.calculate_gradient()),
        ("update_coefficients", lambda: lr.update_coefficients()),
        ("predict", lambda: lr.predict(np.array([[1, 2]])))
    ]
    
    for method_name, method_call in methods_to_test:
        try:
            method_call()
            print(f"❌ {method_name} should have raised error")
        except ValueError as e:
            print(f"✅ {method_name} correctly raised error: {e}")

def test_usage_patterns():
    """Test common usage patterns."""
    print("\n=== Testing Usage Patterns ===")
    
    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    y_train = np.array([3, 7, 11])
    X_val = np.array([[2, 3], [4, 5]])
    y_val = np.array([5, 9])
    
    # Pattern 1: Simple usage (backward compatible)
    print("Pattern 1: Simple usage")
    lr1 = LinearRegression(X_train, y_train)
    cost1 = lr1.calculate_cost()
    print(f"✅ Simple pattern cost: {cost1:.4f}")
    
    # Pattern 2: Advanced usage
    print("\nPattern 2: Advanced usage")
    lr2 = LinearRegression(learning_rate=0.01)
    lr2.fit(X_train, y_train)
    train_cost = lr2.calculate_cost()
    val_cost = lr2.calculate_cost(X_val, y_val)
    predictions = lr2.predict(X_val)
    print(f"✅ Train cost: {train_cost:.4f}, Val cost: {val_cost:.4f}")
    print(f"✅ Predictions: {predictions}")
    
    # Pattern 3: Method chaining
    print("\nPattern 3: Method chaining")
    lr3 = LinearRegression().fit(X_train, y_train)
    cost3 = lr3.calculate_cost()
    print(f"✅ Chained pattern cost: {cost3:.4f}")

if __name__ == "__main__":
    print("Testing Refactored LinearRegression API")
    print("=" * 50)
    
    test_constructor_patterns()
    test_fit_method()
    test_flexible_methods()
    test_predict_method()
    test_error_handling()
    test_usage_patterns()
    
    print("\n" + "=" * 50)
    print("All refactored API tests completed!")
