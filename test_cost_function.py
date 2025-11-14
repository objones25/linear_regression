#!/usr/bin/env python3
"""
Test script to verify cost calculation with the refactored modular API.
"""

import numpy as np
from linear_regression import LinearRegression
from initializers import ZeroInitializer

def test_cost_calculation():
    """Test the cost calculation with proper initialization."""
    print("=== Testing Cost Calculation ===")

    # Create simple test data
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([3, 7, 11, 15])  # Perfect linear relationship

    # Create model and fit
    lr = LinearRegression()
    lr.fit(X, y)

    # Test 1: Calculate cost with zero initialization
    print("Test 1: Cost calculation with zero initialization")
    cost_zero = lr.calculate_cost()
    print(f"✅ Cost with zero coefficients: {cost_zero:.4f}")

    # Test 2: Set optimal coefficients and verify low cost
    print("\nTest 2: Cost calculation with optimal coefficients")
    lr._intercept = 1.0
    lr._coefficients = np.array([1.0, 1.0])  # Close to optimal
    cost_optimal = lr.calculate_cost()
    print(f"✅ Cost with near-optimal coefficients: {cost_optimal:.4f}")

    # Test 3: Verify the cost is lower with better coefficients
    print(f"\nTest 3: Verification")
    print(f"Cost improved from {cost_zero:.4f} to {cost_optimal:.4f}")
    if cost_optimal < cost_zero:
        print("✅ Cost correctly decreased with better coefficients")
    else:
        print("❌ Cost did not decrease as expected")

def test_cost_formula_equivalence():
    """Test that the formula gives correct results."""
    print("\n=== Testing Formula Equivalence ===")

    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([1, 2, 3])

    lr = LinearRegression()
    lr.fit(X, y)

    # Set some test coefficients
    lr._intercept = 0.5
    lr._coefficients = np.array([0.3, 0.7])

    # Calculate using method
    new_cost = lr.calculate_cost()

    # Calculate using formula manually
    m = X.shape[0]
    predictions = lr._intercept + lr._coefficients @ X.T
    old_cost = np.sum((predictions - y) ** 2) / (2 * m)

    print(f"Method cost: {new_cost:.6f}")
    print(f"Manual cost: {old_cost:.6f}")
    print(f"Difference: {abs(new_cost - old_cost):.10f}")

    if abs(new_cost - old_cost) < 1e-10:
        print("✅ Both methods give identical results")
    else:
        print("❌ Methods give different results")

def test_edge_cases():
    """Test edge cases for the cost function."""
    print("\n=== Testing Edge Cases ===")

    # Test with single feature
    print("Test: Single feature")
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])
    lr = LinearRegression()
    lr.fit(X, y)
    cost = lr.calculate_cost()
    print(f"✅ Single feature cost: {cost:.4f}")

    # Test with perfect predictions (zero cost)
    print("\nTest: Perfect predictions")
    X = np.array([[1, 0], [2, 0], [3, 0]])
    y = np.array([1, 2, 3])
    lr = LinearRegression()
    lr.fit(X, y)
    lr._intercept = 0
    lr._coefficients = np.array([1, 0])  # Perfect fit
    cost = lr.calculate_cost()
    print(f"✅ Perfect prediction cost: {cost:.10f}")
    if cost < 1e-10:
        print("✅ Cost is effectively zero for perfect predictions")

def test_cost_with_regularization():
    """Test cost calculation with regularization."""
    print("\n=== Testing Cost with Regularization ===")

    from regularizers import L2Regularizer

    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([1, 2, 3])

    # Without regularization
    lr1 = LinearRegression()
    lr1.fit(X, y)
    lr1._coefficients = np.array([1.0, 1.0])
    cost_no_reg = lr1.calculate_cost()

    # With L2 regularization
    lr2 = LinearRegression(regularizer=L2Regularizer(lambda_=0.1))
    lr2.fit(X, y)
    lr2._coefficients = np.array([1.0, 1.0])
    cost_with_reg = lr2.calculate_cost()

    print(f"Cost without regularization: {cost_no_reg:.6f}")
    print(f"Cost with L2 regularization: {cost_with_reg:.6f}")

    if cost_with_reg > cost_no_reg:
        print("✅ Regularization correctly increases cost")
    else:
        print("❌ Regularization did not increase cost")

if __name__ == "__main__":
    print("Testing Cost Function")
    print("=" * 50)

    test_cost_calculation()
    test_cost_formula_equivalence()
    test_edge_cases()
    test_cost_with_regularization()

    print("\n" + "=" * 50)
    print("All cost function tests completed!")
