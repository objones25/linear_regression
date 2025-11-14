#!/usr/bin/env python3
"""
Test script to verify the updated calculate_cost method with initialization check and np.mean.
"""

import numpy as np
from linear_regression import LinearRegression

def test_cost_calculation():
    """Test the cost calculation with proper initialization."""
    print("=== Testing Cost Calculation ===")
    
    # Create simple test data
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([3, 7, 11, 15])  # Perfect linear relationship: y = 1 + 2*x1
    
    lr = LinearRegression(X, y)
    
    # Test 1: Try to calculate cost without initialization (should raise error)
    print("Test 1: Cost calculation without initialization")
    try:
        cost = lr.calculate_cost()
        print(f"❌ Expected error but got cost: {cost}")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")
    
    # Test 2: Initialize coefficients and calculate cost
    print("\nTest 2: Cost calculation with zero initialization")
    lr._initialize_coefficients()
    cost_zero = lr.calculate_cost()
    print(f"✅ Cost with zero coefficients: {cost_zero:.4f}")
    
    # Test 3: Set optimal coefficients and verify low cost
    print("\nTest 3: Cost calculation with optimal coefficients")
    lr._intercept = 1.0
    lr._coefficients = np.array([1.0, 1.0])  # Close to optimal
    cost_optimal = lr.calculate_cost()
    print(f"✅ Cost with near-optimal coefficients: {cost_optimal:.4f}")
    
    # Test 4: Verify the cost is lower with better coefficients
    print(f"\nTest 4: Verification")
    print(f"Cost improved from {cost_zero:.4f} to {cost_optimal:.4f}")
    if cost_optimal < cost_zero:
        print("✅ Cost correctly decreased with better coefficients")
    else:
        print("❌ Cost did not decrease as expected")

def test_cost_formula_equivalence():
    """Test that the new formula gives same results as the old one."""
    print("\n=== Testing Formula Equivalence ===")
    
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([1, 2, 3])
    
    lr = LinearRegression(X, y)
    lr._initialize_coefficients()
    
    # Set some test coefficients
    lr._intercept = 0.5
    lr._coefficients = np.array([0.3, 0.7])
    
    # Calculate using new method
    new_cost = lr.calculate_cost()
    
    # Calculate using old formula manually
    m = X.shape[0]
    predictions = lr._intercept + lr._coefficients @ X.T
    old_cost = np.sum((predictions - y) ** 2) / (2 * m)
    
    print(f"New method cost: {new_cost:.6f}")
    print(f"Old method cost: {old_cost:.6f}")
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
    lr = LinearRegression(X, y)
    lr._initialize_coefficients()
    cost = lr.calculate_cost()
    print(f"✅ Single feature cost: {cost:.4f}")
    
    # Test with perfect predictions (zero cost)
    print("\nTest: Perfect predictions")
    X = np.array([[1, 0], [2, 0], [3, 0]])
    y = np.array([1, 2, 3])
    lr = LinearRegression(X, y)
    lr._intercept = 0
    lr._coefficients = np.array([1, 0])  # Perfect fit
    cost = lr.calculate_cost()
    print(f"✅ Perfect prediction cost: {cost:.10f}")
    if cost < 1e-10:
        print("✅ Cost is effectively zero for perfect predictions")

if __name__ == "__main__":
    print("Testing Updated Cost Function")
    print("=" * 50)
    
    test_cost_calculation()
    test_cost_formula_equivalence()
    test_edge_cases()
    
    print("\n" + "=" * 50)
    print("All cost function tests completed!")
