#!/usr/bin/env python3
"""
Test script to demonstrate the comprehensive validation system in LinearRegression.
"""

import numpy as np
import warnings
from linear_regression import LinearRegression

def test_valid_input():
    """Test with valid input - should work without errors or warnings."""
    print("=== Testing Valid Input ===")
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([1, 2, 3, 4])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr = LinearRegression(X, y)
        print(f"✅ Created LinearRegression successfully")
        print(f"   X shape: {lr.X.shape}, y shape: {lr.y.shape}")
        if w:
            print(f"   Warnings: {len(w)}")
            for warning in w:
                print(f"   - {warning.message}")
        else:
            print("   No warnings issued")

def test_data_quality_errors():
    """Test data quality validation errors."""
    print("\n=== Testing Data Quality Errors ===")
    
    # Test NaN values
    try:
        X = np.array([[1, 2], [np.nan, 4]])
        y = np.array([1, 2])
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught NaN in X: {e}")
    
    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([1, np.nan])
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught NaN in y: {e}")
    
    # Test infinite values
    try:
        X = np.array([[1, 2], [np.inf, 4]])
        y = np.array([1, 2])
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught inf in X: {e}")
    
    # Test empty arrays
    try:
        X = np.array([]).reshape(0, 2)
        y = np.array([])
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught empty array: {e}")

def test_shape_errors():
    """Test shape validation errors."""
    print("\n=== Testing Shape Errors ===")
    
    # Test y not 1D
    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([[1], [2]])  # 2D instead of 1D
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught 2D y: {e}")
    
    # Test X not 2D
    try:
        X = np.array([1, 2, 3, 4])  # 1D instead of 2D
        y = np.array([1, 2])
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught 1D X: {e}")
    
    # Test mismatched rows
    try:
        X = np.array([[1, 2], [3, 4]])  # 2 rows
        y = np.array([1, 2, 3])  # 3 rows
        lr = LinearRegression(X, y)
    except ValueError as e:
        print(f"✅ Caught mismatched rows: {e}")

def test_type_errors():
    """Test type conversion errors."""
    print("\n=== Testing Type Errors ===")
    
    # Test non-numeric data
    try:
        X = np.array([["a", "b"], ["c", "d"]])
        y = np.array([1, 2])
        lr = LinearRegression(X, y)
    except TypeError as e:
        print(f"✅ Caught non-numeric X: {e}")

def test_mathematical_warnings():
    """Test mathematical property warnings."""
    print("\n=== Testing Mathematical Warnings ===")
    
    # Test rank deficient matrix
    print("Testing rank deficient matrix:")
    X = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]])  # Rank 1, but 3 columns
    y = np.array([1, 2, 3])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr = LinearRegression(X, y)
        for warning in w:
            if "rank deficient" in str(warning.message):
                print(f"✅ Caught rank deficiency warning: {warning.message}")
    
    # Test zero variance columns
    print("\nTesting zero variance columns:")
    X = np.array([[1, 5], [2, 5], [3, 5], [4, 5]])  # Second column is constant
    y = np.array([1, 2, 3, 4])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr = LinearRegression(X, y)
        for warning in w:
            if "constant columns" in str(warning.message):
                print(f"✅ Caught zero variance warning: {warning.message}")

def test_statistical_warnings():
    """Test statistical property warnings."""
    print("\n=== Testing Statistical Warnings ===")
    
    # Test more features than samples
    print("Testing more features than samples:")
    X = np.array([[1, 2, 3, 4, 5]])  # 1 sample, 5 features
    y = np.array([1])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr = LinearRegression(X, y)
        for warning in w:
            if "overfitting" in str(warning.message):
                print(f"✅ Caught overfitting warning: {warning.message}")
    
    # Test few samples relative to features
    print("\nTesting few samples relative to features:")
    X = np.array([[1, 2, 3], [4, 5, 6]])  # 2 samples, 3 features (2 < 3*3)
    y = np.array([1, 2])
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr = LinearRegression(X, y)
        for warning in w:
            if "few samples" in str(warning.message):
                print(f"✅ Caught few samples warning: {warning.message}")

def test_input_conversion():
    """Test automatic input conversion."""
    print("\n=== Testing Input Conversion ===")
    
    # Test list inputs
    X_list = [[1, 2], [3, 4], [5, 6]]
    y_list = [1, 2, 3]
    
    lr = LinearRegression(X_list, y_list)
    print(f"✅ Successfully converted lists to numpy arrays")
    print(f"   X type: {type(lr.X)}, y type: {type(lr.y)}")
    print(f"   X shape: {lr.X.shape}, y shape: {lr.y.shape}")

if __name__ == "__main__":
    print("Testing LinearRegression Validation System")
    print("=" * 50)
    
    test_valid_input()
    test_data_quality_errors()
    test_shape_errors()
    test_type_errors()
    test_mathematical_warnings()
    test_statistical_warnings()
    test_input_conversion()
    
    print("\n" + "=" * 50)
    print("All validation tests completed!")
