#!/usr/bin/env python3
"""
Test script to verify the train method functionality.
"""

import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression

def test_basic_training():
    """Test basic training functionality."""
    print("=== Testing Basic Training ===")
    
    # Create simple linear data: y = 2 + 3*x1 + 1*x2
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 2 + 3*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(100)  # Small noise
    
    # Train model
    lr = LinearRegression(learning_rate=0.01, max_iterations=1000, tolerance=1e-6)
    lr.fit(X, y)
    
    print(f"Initial cost: {lr.calculate_cost():.6f}")
    print(f"Initial coefficients: {lr._coefficients}")
    print(f"Initial intercept: {lr._intercept:.6f}")
    
    # Train the model
    costs = lr.train(verbose=True)
    
    print(f"\nFinal cost: {lr.calculate_cost():.6f}")
    print(f"Final coefficients: {lr._coefficients}")
    print(f"Final intercept: {lr._intercept:.6f}")
    print(f"Expected: intercept=2.0, coefficients=[3.0, 1.0]")
    
    # Check if we're close to expected values
    expected_intercept = 2.0
    expected_coefficients = np.array([3.0, 1.0])
    
    intercept_close = abs(lr._intercept - expected_intercept) < 0.1
    coefficients_close = np.allclose(lr._coefficients, expected_coefficients, atol=0.1)
    
    print(f"✅ Intercept close to expected: {intercept_close}")
    print(f"✅ Coefficients close to expected: {coefficients_close}")
    
    return costs

def test_convergence():
    """Test convergence behavior."""
    print("\n=== Testing Convergence ===")
    
    # Create perfect linear data (no noise)
    X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y = np.array([5, 8, 11, 14])  # y = -1 + 2*x1 + 1*x2
    
    # Test with high tolerance (should converge quickly)
    lr1 = LinearRegression(learning_rate=0.1, max_iterations=1000, tolerance=1e-3)
    lr1.fit(X, y)
    costs1 = lr1.train(verbose=True)
    print(f"High tolerance - converged in {len(costs1)} iterations")
    
    # Test with low tolerance (should take more iterations)
    lr2 = LinearRegression(learning_rate=0.1, max_iterations=1000, tolerance=1e-8)
    lr2.fit(X, y)
    costs2 = lr2.train(verbose=False)
    print(f"Low tolerance - converged in {len(costs2)} iterations")
    
    print(f"✅ High tolerance converged faster: {len(costs1) < len(costs2)}")

def test_max_iterations():
    """Test maximum iterations limit."""
    print("\n=== Testing Maximum Iterations ===")
    
    X = np.array([[1, 2], [2, 3], [3, 4]])
    y = np.array([1, 2, 3])
    
    # Test with very low max_iterations
    lr = LinearRegression(learning_rate=0.001, max_iterations=50, tolerance=1e-10)
    lr.fit(X, y)
    costs = lr.train(verbose=True)
    
    print(f"✅ Stopped at max iterations: {len(costs) == 50}")

def test_learning_rates():
    """Test different learning rates."""
    print("\n=== Testing Different Learning Rates ===")
    
    X = np.random.randn(50, 2)
    y = 1 + 2*X[:, 0] + 3*X[:, 1] + 0.1*np.random.randn(50)
    
    learning_rates = [0.001, 0.01, 0.1]
    
    for lr_rate in learning_rates:
        lr = LinearRegression(learning_rate=lr_rate, max_iterations=500, tolerance=1e-6)
        lr.fit(X, y)
        costs = lr.train(verbose=False)
        
        print(f"Learning rate {lr_rate}: {len(costs)} iterations, final cost: {costs[-1]:.6f}")

def test_training_workflow():
    """Test complete training workflow."""
    print("\n=== Testing Complete Workflow ===")
    
    # Generate training and test data
    np.random.seed(123)
    X_train = np.random.randn(80, 2)
    y_train = 1.5 + 2*X_train[:, 0] + 0.5*X_train[:, 1] + 0.1*np.random.randn(80)
    
    X_test = np.random.randn(20, 2)
    y_test = 1.5 + 2*X_test[:, 0] + 0.5*X_test[:, 1] + 0.1*np.random.randn(20)
    
    # Create and train model
    lr = LinearRegression(learning_rate=0.01, max_iterations=1000)
    lr.fit(X_train, y_train)
    
    # Calculate initial costs
    initial_train_cost = lr.calculate_cost()
    initial_test_cost = lr.calculate_cost(X_test, y_test)
    
    # Train the model
    costs = lr.train(verbose=False)
    
    # Calculate final costs
    final_train_cost = lr.calculate_cost()
    final_test_cost = lr.calculate_cost(X_test, y_test)
    
    # Make predictions
    predictions = lr.predict(X_test)
    
    print(f"Initial train cost: {initial_train_cost:.6f}")
    print(f"Final train cost: {final_train_cost:.6f}")
    print(f"Initial test cost: {initial_test_cost:.6f}")
    print(f"Final test cost: {final_test_cost:.6f}")
    print(f"Training improved cost: {final_train_cost < initial_train_cost}")
    print(f"Test predictions shape: {predictions.shape}")
    print(f"✅ Complete workflow successful")

def test_error_handling():
    """Test error handling for train method."""
    print("\n=== Testing Error Handling ===")
    
    # Test training unfitted model
    lr = LinearRegression()
    try:
        lr.train()
        print("❌ Should have raised error")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

if __name__ == "__main__":
    print("Testing Train Method")
    print("=" * 50)
    
    costs = test_basic_training()
    test_convergence()
    test_max_iterations()
    test_learning_rates()
    test_training_workflow()
    test_error_handling()
    
    print("\n" + "=" * 50)
    print("All train method tests completed!")
    
    # Optional: Plot cost curve if matplotlib is available
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(costs)
        plt.title('Training Cost Over Iterations')
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.grid(True)
        plt.savefig('training_cost_curve.png')
        print("\n📊 Cost curve saved as 'training_cost_curve.png'")
    except ImportError:
        print("\n📊 Matplotlib not available - skipping cost curve plot")
