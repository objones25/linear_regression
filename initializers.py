"""
Weight initialization strategies for linear regression.

Provides various initialization methods for model coefficients and intercept.
Different initialization strategies can affect convergence speed and final performance.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple


class WeightInitializer(ABC):
    """
    Abstract base class for weight initialization strategies.

    All initializers must implement the initialize method which returns
    the initial intercept (bias) and coefficients (weights) for the model.
    """

    @abstractmethod
    def initialize(self, n_features: int) -> Tuple[float, np.ndarray]:
        """
        Initialize weights for a linear model.

        Args:
            n_features: Number of features in the input data

        Returns:
            Tuple of (intercept, coefficients) where:
            - intercept: float (bias term)
            - coefficients: np.ndarray of shape (n_features,)
        """
        pass

    def __repr__(self) -> str:
        """String representation of the initializer."""
        return f"{self.__class__.__name__}()"


class ZeroInitializer(WeightInitializer):
    """
    Initialize all weights to zero.

    This is the simplest initialization strategy and is often used as a baseline.
    Works well for linear regression with gradient descent since the problem is convex.

    Example:
        >>> init = ZeroInitializer()
        >>> intercept, coefficients = init.initialize(n_features=3)
        >>> assert intercept == 0.0
        >>> assert np.all(coefficients == 0.0)
    """

    def initialize(self, n_features: int) -> Tuple[float, np.ndarray]:
        """
        Initialize all weights to zero.

        Args:
            n_features: Number of features

        Returns:
            (0.0, np.zeros(n_features))
        """
        intercept = 0.0
        coefficients = np.zeros(n_features)
        return intercept, coefficients


class RandomInitializer(WeightInitializer):
    """
    Initialize weights with small random values from a normal distribution.

    Random initialization can help with convergence in some cases and is
    useful for breaking symmetry in neural networks (though less critical for
    linear regression).

    Args:
        scale: Standard deviation of the normal distribution (default: 0.01)
        seed: Random seed for reproducibility (default: None)

    Example:
        >>> init = RandomInitializer(scale=0.01, seed=42)
        >>> intercept, coefficients = init.initialize(n_features=3)
        >>> assert abs(intercept) < 0.1  # Small random value
        >>> assert np.all(np.abs(coefficients) < 0.1)
    """

    def __init__(self, scale: float = 0.01, seed: int = None):
        """
        Initialize the random initializer.

        Args:
            scale: Standard deviation of the normal distribution
            seed: Random seed for reproducibility
        """
        self.scale = scale
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)

    def initialize(self, n_features: int) -> Tuple[float, np.ndarray]:
        """
        Initialize weights with small random values.

        Args:
            n_features: Number of features

        Returns:
            (random_intercept, random_coefficients)
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        intercept = np.random.randn() * self.scale
        coefficients = np.random.randn(n_features) * self.scale
        return intercept, coefficients

    def __repr__(self) -> str:
        return f"RandomInitializer(scale={self.scale}, seed={self.seed})"


class XavierInitializer(WeightInitializer):
    """
    Xavier/Glorot initialization.

    Initializes weights from a normal distribution with variance scaled by
    the number of input features. This helps maintain similar variance of
    activations and gradients across layers.

    Formula: weights ~ N(0, 1/n_features)

    Reference:
        "Understanding the difficulty of training deep feedforward neural networks"
        - Glorot & Bengio, 2010

    Example:
        >>> init = XavierInitializer(seed=42)
        >>> intercept, coefficients = init.initialize(n_features=100)
        >>> # Variance should be approximately 1/100
        >>> assert 0.008 < np.var(coefficients) < 0.012
    """

    def __init__(self, seed: int = None):
        """
        Initialize the Xavier initializer.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)

    def initialize(self, n_features: int) -> Tuple[float, np.ndarray]:
        """
        Initialize weights using Xavier initialization.

        Args:
            n_features: Number of features

        Returns:
            (0.0, xavier_initialized_coefficients)
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        intercept = 0.0
        scale = np.sqrt(1.0 / n_features)
        coefficients = np.random.randn(n_features) * scale
        return intercept, coefficients

    def __repr__(self) -> str:
        return f"XavierInitializer(seed={self.seed})"


class HeInitializer(WeightInitializer):
    """
    He initialization (also called Kaiming initialization).

    Initializes weights from a normal distribution with variance scaled by
    2/n_features. Designed for ReLU activations but can be useful for other
    cases where you want slightly larger initial weights.

    Formula: weights ~ N(0, 2/n_features)

    Reference:
        "Delving Deep into Rectifiers: Surpassing Human-Level Performance on
        ImageNet Classification" - He et al., 2015

    Example:
        >>> init = HeInitializer(seed=42)
        >>> intercept, coefficients = init.initialize(n_features=100)
        >>> # Variance should be approximately 2/100
        >>> assert 0.015 < np.var(coefficients) < 0.025
    """

    def __init__(self, seed: int = None):
        """
        Initialize the He initializer.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)

    def initialize(self, n_features: int) -> Tuple[float, np.ndarray]:
        """
        Initialize weights using He initialization.

        Args:
            n_features: Number of features

        Returns:
            (0.0, he_initialized_coefficients)
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        intercept = 0.0
        scale = np.sqrt(2.0 / n_features)
        coefficients = np.random.randn(n_features) * scale
        return intercept, coefficients

    def __repr__(self) -> str:
        return f"HeInitializer(seed={self.seed})"
