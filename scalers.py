"""
Feature scaling strategies for linear regression.

Provides different scaling methods to normalize features for improved
training convergence and numerical stability.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple


class FeatureScaler(ABC):
    """
    Abstract base class for feature scaling strategies.

    Feature scaling transforms input features to a common scale, which can:
    - Speed up convergence of gradient descent
    - Improve numerical stability
    - Prevent features with large magnitudes from dominating
    """

    def __init__(self):
        """Initialize the scaler."""
        self._is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray) -> 'FeatureScaler':
        """
        Compute scaling parameters from training data.

        Args:
            X: Training feature matrix (n_samples, n_features)

        Returns:
            self (for method chaining)
        """
        pass

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply scaling transformation to features.

        Args:
            X: Feature matrix to transform (n_samples, n_features)

        Returns:
            Scaled feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        pass

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit to data, then transform it.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Scaled feature matrix
        """
        return self.fit(X).transform(X)

    @abstractmethod
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Reverse the scaling transformation.

        Args:
            X: Scaled feature matrix (n_samples, n_features)

        Returns:
            Original-scale feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        pass

    def __repr__(self) -> str:
        """String representation of the scaler."""
        return f"{self.__class__.__name__}(fitted={self._is_fitted})"


class NoScaling(FeatureScaler):
    """
    No-op scaler that performs no transformation.

    Useful as a default when scaling is not desired.

    Example:
        >>> scaler = NoScaling()
        >>> X_scaled = scaler.fit_transform(X)  # Returns X unchanged
    """

    def fit(self, X: np.ndarray) -> 'NoScaling':
        """
        Fit scaler (no-op).

        Args:
            X: Feature matrix

        Returns:
            self
        """
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features (no-op).

        Args:
            X: Feature matrix

        Returns:
            Unchanged feature matrix
        """
        return X.copy()

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform (no-op).

        Args:
            X: Feature matrix

        Returns:
            Unchanged feature matrix
        """
        return X.copy()


class StandardScaler(FeatureScaler):
    """
    Standardize features by removing mean and scaling to unit variance.

    The standard score of a sample x is calculated as:
        z = (x - μ) / σ

    Where μ is the mean and σ is the standard deviation.

    Features with zero variance are left unchanged (avoid division by zero).

    Attributes:
        mean_: Mean value for each feature (computed during fit)
        std_: Standard deviation for each feature (computed during fit)

    Example:
        >>> scaler = StandardScaler()
        >>> X_train_scaled = scaler.fit_transform(X_train)
        >>> X_test_scaled = scaler.transform(X_test)
    """

    def __init__(self):
        """Initialize StandardScaler."""
        super().__init__()
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> 'StandardScaler':
        """
        Compute mean and standard deviation from training data.

        Args:
            X: Training feature matrix (n_samples, n_features)

        Returns:
            self (for method chaining)
        """
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)

        # Avoid division by zero for constant features
        # Replace std=0 with 1 (no scaling for those features)
        self.std_[self.std_ == 0] = 1.0

        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Standardize features using computed mean and std.

        Args:
            X: Feature matrix to transform (n_samples, n_features)

        Returns:
            Standardized feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        if not self._is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        return (X - self.mean_) / self.std_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Reverse standardization to original scale.

        Args:
            X: Standardized feature matrix (n_samples, n_features)

        Returns:
            Original-scale feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        if not self._is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        return X * self.std_ + self.mean_

    def __repr__(self) -> str:
        """String representation of the scaler."""
        if self._is_fitted:
            return f"StandardScaler(mean={self.mean_}, std={self.std_})"
        return "StandardScaler(fitted=False)"


class MinMaxScaler(FeatureScaler):
    """
    Transform features by scaling to a given range.

    Scales each feature to the range [feature_range[0], feature_range[1]].

    The transformation is given by:
        X_scaled = X_std * (max - min) + min
        where X_std = (X - X.min) / (X.max - X.min)

    Features with zero range are left at the minimum value.

    Attributes:
        feature_range: Desired range (min, max) for scaled features
        min_: Minimum value for each feature (computed during fit)
        max_: Maximum value for each feature (computed during fit)
        scale_: Scale factor for each feature
        data_min_: Minimum value in training data per feature
        data_range_: Range (max - min) in training data per feature

    Example:
        >>> scaler = MinMaxScaler(feature_range=(0, 1))
        >>> X_train_scaled = scaler.fit_transform(X_train)
        >>> X_test_scaled = scaler.transform(X_test)
    """

    def __init__(self, feature_range: Tuple[float, float] = (0, 1)):
        """
        Initialize MinMaxScaler.

        Args:
            feature_range: Desired range (min, max) for scaled features
        """
        super().__init__()
        self.feature_range = feature_range
        self.data_min_ = None
        self.data_max_ = None
        self.data_range_ = None
        self.scale_ = None
        self.min_ = None

    def fit(self, X: np.ndarray) -> 'MinMaxScaler':
        """
        Compute min and max from training data.

        Args:
            X: Training feature matrix (n_samples, n_features)

        Returns:
            self (for method chaining)
        """
        self.data_min_ = np.min(X, axis=0)
        self.data_max_ = np.max(X, axis=0)
        self.data_range_ = self.data_max_ - self.data_min_

        # Avoid division by zero for constant features
        # Replace range=0 with 1 (no scaling for those features)
        self.data_range_[self.data_range_ == 0] = 1.0

        # Compute scale and min for transformation
        feature_min, feature_max = self.feature_range
        self.scale_ = (feature_max - feature_min) / self.data_range_
        self.min_ = feature_min - self.data_min_ * self.scale_

        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Scale features to the specified range.

        Args:
            X: Feature matrix to transform (n_samples, n_features)

        Returns:
            Scaled feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        if not self._is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        return X * self.scale_ + self.min_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Reverse scaling to original range.

        Args:
            X: Scaled feature matrix (n_samples, n_features)

        Returns:
            Original-scale feature matrix

        Raises:
            ValueError: If scaler not fitted
        """
        if not self._is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        return (X - self.min_) / self.scale_

    def __repr__(self) -> str:
        """String representation of the scaler."""
        if self._is_fitted:
            return (f"MinMaxScaler(feature_range={self.feature_range}, "
                    f"data_min={self.data_min_}, data_max={self.data_max_})")
        return f"MinMaxScaler(feature_range={self.feature_range}, fitted=False)"
