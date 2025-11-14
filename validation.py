"""
Data validation module for linear regression.

Provides comprehensive validation of input data including type checking,
quality validation, shape verification, and mathematical/statistical property checks.
"""

import numpy as np
import warnings
from typing import Tuple, Any


class DataValidator:
    """
    Static validation class for linear regression input data.

    Validation is performed in a specific order:
    1. Type conversion and basic validation
    2. Data quality checks (NaN, infinity, empty arrays)
    3. Shape and structure validation
    4. Mathematical properties (rank, condition number)
    5. Statistical properties (sample size, overfitting risk)
    """

    @staticmethod
    def validate_and_convert(X: Any, y: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert inputs to numpy arrays and validate basic types.

        Args:
            X: Feature matrix (any array-like)
            y: Target vector (any array-like)

        Returns:
            Tuple of (X, y) as numpy arrays with float dtype

        Raises:
            TypeError: If X or y cannot be converted to numeric numpy arrays
        """
        try:
            X = np.asarray(X, dtype=float)
        except (ValueError, TypeError) as e:
            raise TypeError(f"X cannot be converted to a numeric numpy array: {e}")

        try:
            y = np.asarray(y, dtype=float)
        except (ValueError, TypeError) as e:
            raise TypeError(f"y cannot be converted to a numeric numpy array: {e}")

        return X, y

    @staticmethod
    def validate_data_quality(X: np.ndarray, y: np.ndarray) -> None:
        """
        Validate data quality - raise errors for critical issues.

        Args:
            X: Feature matrix (numpy array)
            y: Target vector (numpy array)

        Raises:
            ValueError: If data contains empty arrays, NaN, or infinite values
        """
        # Check for empty arrays
        if X.size == 0:
            raise ValueError("X cannot be empty")
        if y.size == 0:
            raise ValueError("y cannot be empty")

        # Check for NaN values
        if np.isnan(X).any():
            raise ValueError("X contains NaN values")
        if np.isnan(y).any():
            raise ValueError("y contains NaN values")

        # Check for infinite values
        if np.isinf(X).any():
            raise ValueError("X contains infinite values")
        if np.isinf(y).any():
            raise ValueError("y contains infinite values")

    @staticmethod
    def validate_shapes(X: np.ndarray, y: np.ndarray) -> None:
        """
        Validate array shapes and structure - raise errors for incompatible shapes.

        Args:
            X: Feature matrix (numpy array)
            y: Target vector (numpy array)

        Raises:
            ValueError: If shapes are incompatible or dimensions are wrong
        """
        if y.ndim != 1:
            raise ValueError("y must be a 1D vector")
        if X.ndim != 2:
            raise ValueError("X must be a 2D matrix")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if X.shape[1] < 1:
            raise ValueError("X must have at least one column")

    @staticmethod
    def validate_mathematical_properties(X: np.ndarray) -> None:
        """
        Validate mathematical properties - issue warnings for potential issues.

        Args:
            X: Feature matrix (numpy array)

        Warnings:
            UserWarning: For rank deficiency, zero-variance features, or high condition numbers
        """
        # Check for rank deficiency
        rank = np.linalg.matrix_rank(X)
        if rank < X.shape[1]:
            warnings.warn(
                f"X is rank deficient (rank={rank}, columns={X.shape[1]}). "
                "This may cause numerical instability in matrix inversion.",
                UserWarning
            )

        # Check for zero-variance columns (constant features)
        variances = np.var(X, axis=0)
        zero_var_cols = np.where(variances == 0)[0]
        if len(zero_var_cols) > 0:
            warnings.warn(
                f"X has {len(zero_var_cols)} constant columns (zero variance) "
                f"at indices {zero_var_cols.tolist()}. "
                "These features provide no predictive value.",
                UserWarning
            )

        # Check condition number for numerical stability
        try:
            cond_num = np.linalg.cond(X)
            if cond_num > 1e12:
                warnings.warn(
                    f"X has a very high condition number ({cond_num:.2e}). "
                    "This indicates potential numerical instability.",
                    UserWarning
                )
        except np.linalg.LinAlgError:
            warnings.warn(
                "Could not compute condition number for X. Matrix may be singular.",
                UserWarning
            )

    @staticmethod
    def validate_statistical_properties(X: np.ndarray, y: np.ndarray) -> None:
        """
        Validate statistical properties - issue warnings for potential issues.

        Args:
            X: Feature matrix (numpy array)
            y: Target vector (numpy array)

        Warnings:
            UserWarning: For overfitting risk, few samples, or large datasets
        """
        n_samples, n_features = X.shape

        # Check for more features than samples (overfitting risk)
        if n_features >= n_samples:
            warnings.warn(
                f"Number of features ({n_features}) >= number of samples ({n_samples}). "
                "This may lead to overfitting.",
                UserWarning
            )

        # Check for very few samples relative to features
        elif n_samples < 3 * n_features:
            warnings.warn(
                f"Relatively few samples ({n_samples}) for number of features ({n_features}). "
                "Consider collecting more data for better generalization.",
                UserWarning
            )

        # Check for very large arrays (memory warning)
        total_elements = X.size + y.size
        if total_elements > 1e7:  # More than 10 million elements
            memory_mb = (total_elements * 8) / (1024 * 1024)  # Assuming float64
            warnings.warn(
                f"Large dataset detected (~{memory_mb:.1f} MB). "
                "This may cause memory issues on some systems.",
                UserWarning
            )

    @staticmethod
    def validate_all(X: Any, y: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run complete validation pipeline.

        Convenience method that runs all validations in the correct order:
        1. Type conversion
        2. Data quality
        3. Shape validation
        4. Mathematical properties
        5. Statistical properties

        Args:
            X: Feature matrix (any array-like)
            y: Target vector (any array-like)

        Returns:
            Tuple of (X, y) as validated numpy arrays

        Raises:
            TypeError: If inputs cannot be converted to numeric arrays
            ValueError: If data quality or shape validation fails
        """
        # Convert to numpy arrays and validate types
        X, y = DataValidator.validate_and_convert(X, y)

        # Critical validations (raise errors)
        DataValidator.validate_data_quality(X, y)
        DataValidator.validate_shapes(X, y)

        # Advisory validations (issue warnings)
        DataValidator.validate_mathematical_properties(X)
        DataValidator.validate_statistical_properties(X, y)

        return X, y
