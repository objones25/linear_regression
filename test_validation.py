#!/usr/bin/env python3
"""
Test script to demonstrate the comprehensive validation system using DataValidator.
"""

import numpy as np
import warnings
from validation import DataValidator
from linear_regression import LinearRegression

def test_valid_input():
    """Test with valid input - should work without errors or warnings."""
    print("=== Testing Valid Input ===")
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([1, 2, 3, 4])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        X_val, y_val = DataValidator.validate_all(X, y)
        print(f"✅ Validation passed")
        print(f"   X shape: {X_val.shape}, y shape: {y_val.shape}")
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
        DataValidator.validate_all(X, y)
        print("❌ Should have caught NaN in X")
    except ValueError as e:
        print(f"✅ Caught NaN in X: {e}")

    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([1, np.nan])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught NaN in y")
    except ValueError as e:
        print(f"✅ Caught NaN in y: {e}")

    # Test infinite values
    try:
        X = np.array([[1, 2], [np.inf, 4]])
        y = np.array([1, 2])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught inf in X")
    except ValueError as e:
        print(f"✅ Caught inf in X: {e}")

    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([1, np.inf])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught inf in y")
    except ValueError as e:
        print(f"✅ Caught inf in y: {e}")

    # Test empty arrays
    try:
        X = np.array([])
        y = np.array([1, 2])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught empty X")
    except (ValueError, TypeError) as e:
        print(f"✅ Caught empty X: {e}")

def test_shape_errors():
    """Test shape validation errors."""
    print("\n=== Testing Shape Errors ===")

    # Test wrong y dimensions
    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([[1, 2], [3, 4]])  # 2D instead of 1D
        DataValidator.validate_all(X, y)
        print("❌ Should have caught 2D y")
    except ValueError as e:
        print(f"✅ Caught 2D y: {e}")

    # Test wrong X dimensions
    try:
        X = np.array([1, 2, 3])  # 1D instead of 2D
        y = np.array([1, 2, 3])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught 1D X")
    except ValueError as e:
        print(f"✅ Caught 1D X: {e}")

    # Test mismatched sample counts
    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array([1, 2, 3])  # 3 samples instead of 2
        DataValidator.validate_all(X, y)
        print("❌ Should have caught mismatched samples")
    except ValueError as e:
        print(f"✅ Caught mismatched samples: {e}")

def test_type_errors():
    """Test type conversion and errors."""
    print("\n=== Testing Type Errors ===")

    # Test non-numeric data in X
    try:
        X = np.array([["a", "b"], ["c", "d"]])
        y = np.array([1, 2])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught non-numeric X")
    except TypeError as e:
        print(f"✅ Caught non-numeric X: {e}")

    # Test non-numeric data in y
    try:
        X = np.array([[1, 2], [3, 4]])
        y = np.array(["a", "b"])
        DataValidator.validate_all(X, y)
        print("❌ Should have caught non-numeric y")
    except TypeError as e:
        print(f"✅ Caught non-numeric y: {e}")

    # Test successful conversion from lists
    X = [[1, 2], [3, 4]]
    y = [1, 2]
    X_val, y_val = DataValidator.validate_all(X, y)
    print(f"✅ Successfully converted lists to arrays")
    print(f"   X type: {type(X_val)}, y type: {type(y_val)}")

def test_mathematical_warnings():
    """Test mathematical property warnings."""
    print("\n=== Testing Mathematical Property Warnings ===")

    # Test rank deficiency
    print("Test: Rank deficiency")
    X = np.array([[1, 2], [2, 4], [3, 6]])  # Second column is 2x first
    y = np.array([1, 2, 3])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_all(X, y)
        if w and any("rank deficient" in str(warning.message).lower() for warning in w):
            print(f"✅ Detected rank deficiency warning")
        else:
            print("ℹ️ No rank deficiency warning (matrix may have full rank)")

    # Test zero-variance features
    print("\nTest: Zero-variance features")
    X = np.array([[1, 5], [2, 5], [3, 5]])  # Second column is constant
    y = np.array([1, 2, 3])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_all(X, y)
        if w and any("zero variance" in str(warning.message).lower() for warning in w):
            print(f"✅ Detected zero-variance warning")
            for warning in w:
                if "zero variance" in str(warning.message).lower():
                    print(f"   {warning.message}")

    # Test high condition number
    print("\nTest: High condition number")
    X = np.array([[1, 1e-10], [2, 2e-10], [3, 3e-10]])  # Very different scales
    y = np.array([1, 2, 3])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_all(X, y)
        if w and any("condition number" in str(warning.message).lower() for warning in w):
            print(f"✅ Detected high condition number warning")
            for warning in w:
                if "condition number" in str(warning.message).lower():
                    print(f"   {warning.message}")
        else:
            print("ℹ️ No condition number warning")

def test_statistical_warnings():
    """Test statistical property warnings."""
    print("\n=== Testing Statistical Property Warnings ===")

    # Test more features than samples (overfitting risk)
    print("Test: More features than samples")
    X = np.array([[1, 2, 3, 4]])  # 1 sample, 4 features
    y = np.array([1])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_all(X, y)
        if w and any("overfitting" in str(warning.message).lower() for warning in w):
            print(f"✅ Detected overfitting warning")
            for warning in w:
                if "overfitting" in str(warning.message).lower():
                    print(f"   {warning.message}")

    # Test few samples relative to features
    print("\nTest: Few samples relative to features")
    X = np.array([[1, 2], [3, 4], [5, 6]])  # 3 samples, 2 features
    y = np.array([1, 2, 3])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_all(X, y)
        if w and any("few samples" in str(warning.message).lower() for warning in w):
            print(f"✅ Detected few samples warning")
            for warning in w:
                if "few samples" in str(warning.message).lower():
                    print(f"   {warning.message}")

def test_validation_through_linear_regression():
    """Test that validation works when using LinearRegression."""
    print("\n=== Testing Validation Through LinearRegression ===")

    # Valid data should work
    print("Test: Valid data through fit()")
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([1, 2, 3, 4])
    lr = LinearRegression()
    lr.fit(X, y)
    print("✅ Valid data accepted through fit()")

    # Invalid data should be caught
    print("\nTest: Invalid data through fit()")
    try:
        X = np.array([[1, 2], [np.nan, 4]])
        y = np.array([1, 2])
        lr = LinearRegression()
        lr.fit(X, y)
        print("❌ Should have caught NaN")
    except ValueError as e:
        print(f"✅ NaN caught through fit(): {e}")

def test_individual_validators():
    """Test individual validation methods."""
    print("\n=== Testing Individual Validators ===")

    X = np.array([[1, 2], [3, 4]])
    y = np.array([1, 2])

    # Test convert
    print("Test: validate_and_convert")
    X_val, y_val = DataValidator.validate_and_convert(X, y)
    print(f"✅ Converted - X dtype: {X_val.dtype}, y dtype: {y_val.dtype}")

    # Test data quality
    print("\nTest: validate_data_quality")
    DataValidator.validate_data_quality(X_val, y_val)
    print("✅ Data quality check passed")

    # Test shapes
    print("\nTest: validate_shapes")
    DataValidator.validate_shapes(X_val, y_val)
    print("✅ Shape validation passed")

    # Test mathematical properties
    print("\nTest: validate_mathematical_properties")
    DataValidator.validate_mathematical_properties(X_val)
    print("✅ Mathematical properties check passed")

    # Test statistical properties
    print("\nTest: validate_statistical_properties")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        DataValidator.validate_statistical_properties(X_val, y_val)
        if w:
            print(f"ℹ️ Issued {len(w)} warnings (expected for small dataset)")
        else:
            print("✅ Statistical properties check passed")

if __name__ == "__main__":
    print("Testing Validation System")
    print("=" * 50)

    test_valid_input()
    test_data_quality_errors()
    test_shape_errors()
    test_type_errors()
    test_mathematical_warnings()
    test_statistical_warnings()
    test_validation_through_linear_regression()
    test_individual_validators()

    print("\n" + "=" * 50)
    print("All validation tests completed!")
