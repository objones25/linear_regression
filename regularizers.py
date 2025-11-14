"""
Regularization methods for linear regression.

Provides various regularization techniques to prevent overfitting and improve
model generalization, including L1 (Lasso), L2 (Ridge), and Elastic Net.
"""

import numpy as np
from abc import ABC, abstractmethod


class Regularizer(ABC):
    """
    Abstract base class for regularization methods.

    Regularizers add penalty terms to the cost function and gradients
    to discourage large weights and prevent overfitting.
    """

    @abstractmethod
    def compute_cost_penalty(self, coefficients: np.ndarray) -> float:
        """
        Compute the regularization penalty for the cost function.

        Args:
            coefficients: Model coefficients (weights)

        Returns:
            Regularization penalty term to add to the cost
        """
        pass

    @abstractmethod
    def compute_gradient_penalty(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Compute the regularization penalty for the gradient.

        Args:
            coefficients: Model coefficients (weights)

        Returns:
            Regularization penalty term to add to the gradient
        """
        pass

    def __repr__(self) -> str:
        """String representation of the regularizer."""
        return f"{self.__class__.__name__}()"


class NoRegularization(Regularizer):
    """
    No regularization (default behavior).

    Returns zero penalties for both cost and gradient.
    Use this when you don't want any regularization.

    Example:
        >>> reg = NoRegularization()
        >>> coef = np.array([1.0, 2.0, 3.0])
        >>> assert reg.compute_cost_penalty(coef) == 0.0
        >>> assert np.all(reg.compute_gradient_penalty(coef) == 0.0)
    """

    def compute_cost_penalty(self, coefficients: np.ndarray) -> float:
        """
        Return zero cost penalty.

        Args:
            coefficients: Model coefficients

        Returns:
            0.0
        """
        return 0.0

    def compute_gradient_penalty(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Return zero gradient penalty.

        Args:
            coefficients: Model coefficients

        Returns:
            np.zeros with same shape as coefficients
        """
        return np.zeros_like(coefficients)


class L1Regularizer(Regularizer):
    """
    L1 regularization (Lasso).

    Adds penalty proportional to the absolute value of coefficients:
        Penalty = λ * Σ|θ_i|

    Properties:
    - Encourages sparsity (drives some coefficients to exactly zero)
    - Useful for feature selection
    - Creates sparse models

    Args:
        lambda_: Regularization strength (default: 0.01)
                Higher values = stronger regularization

    Example:
        >>> reg = L1Regularizer(lambda_=0.1)
        >>> coef = np.array([1.0, -2.0, 3.0])
        >>> penalty = reg.compute_cost_penalty(coef)
        >>> assert penalty == 0.1 * (1.0 + 2.0 + 3.0)  # 0.6
    """

    def __init__(self, lambda_: float = 0.01):
        """
        Initialize L1 regularizer.

        Args:
            lambda_: Regularization strength
        """
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative")
        self.lambda_ = lambda_

    def compute_cost_penalty(self, coefficients: np.ndarray) -> float:
        """
        Compute L1 cost penalty: λ * Σ|θ_i|

        Args:
            coefficients: Model coefficients

        Returns:
            L1 penalty term
        """
        return self.lambda_ * np.sum(np.abs(coefficients))

    def compute_gradient_penalty(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Compute L1 gradient penalty: λ * sign(θ)

        Args:
            coefficients: Model coefficients

        Returns:
            L1 gradient penalty
        """
        return self.lambda_ * np.sign(coefficients)

    def __repr__(self) -> str:
        return f"L1Regularizer(lambda_={self.lambda_})"


class L2Regularizer(Regularizer):
    """
    L2 regularization (Ridge).

    Adds penalty proportional to the square of coefficients:
        Penalty = (λ/2) * Σθ_i²

    Properties:
    - Shrinks coefficients toward zero (but not to exactly zero)
    - Encourages small, distributed weights
    - Helps with multicollinearity
    - Most commonly used regularization

    Args:
        lambda_: Regularization strength (default: 0.01)
                Higher values = stronger regularization

    Example:
        >>> reg = L2Regularizer(lambda_=0.1)
        >>> coef = np.array([1.0, 2.0, 3.0])
        >>> penalty = reg.compute_cost_penalty(coef)
        >>> assert penalty == 0.1/2 * (1.0 + 4.0 + 9.0)  # 0.7
    """

    def __init__(self, lambda_: float = 0.01):
        """
        Initialize L2 regularizer.

        Args:
            lambda_: Regularization strength
        """
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative")
        self.lambda_ = lambda_

    def compute_cost_penalty(self, coefficients: np.ndarray) -> float:
        """
        Compute L2 cost penalty: (λ/2) * Σθ_i²

        Args:
            coefficients: Model coefficients

        Returns:
            L2 penalty term
        """
        return (self.lambda_ / 2.0) * np.sum(coefficients ** 2)

    def compute_gradient_penalty(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Compute L2 gradient penalty: λ * θ

        Args:
            coefficients: Model coefficients

        Returns:
            L2 gradient penalty
        """
        return self.lambda_ * coefficients

    def __repr__(self) -> str:
        return f"L2Regularizer(lambda_={self.lambda_})"


class ElasticNetRegularizer(Regularizer):
    """
    Elastic Net regularization (combination of L1 and L2).

    Combines L1 and L2 penalties with a mixing parameter:
        Penalty = λ * [l1_ratio * Σ|θ_i| + (1 - l1_ratio)/2 * Σθ_i²]

    Properties:
    - Combines benefits of L1 (sparsity) and L2 (stability)
    - l1_ratio controls the balance between L1 and L2
    - l1_ratio=1.0: Pure L1 (Lasso)
    - l1_ratio=0.0: Pure L2 (Ridge)
    - Useful when you have many correlated features

    Args:
        lambda_: Overall regularization strength (default: 0.01)
        l1_ratio: Mixing parameter between L1 and L2 (default: 0.5)
                 Must be between 0.0 and 1.0

    Reference:
        "Regularization and variable selection via the elastic net"
        - Zou & Hastie, 2005

    Example:
        >>> reg = ElasticNetRegularizer(lambda_=0.1, l1_ratio=0.5)
        >>> coef = np.array([1.0, 2.0, 3.0])
        >>> penalty = reg.compute_cost_penalty(coef)
        >>> # 0.1 * [0.5 * 6.0 + 0.5/2 * 14.0] = 0.65
    """

    def __init__(self, lambda_: float = 0.01, l1_ratio: float = 0.5):
        """
        Initialize Elastic Net regularizer.

        Args:
            lambda_: Overall regularization strength
            l1_ratio: L1 vs L2 mixing ratio (0 to 1)
        """
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative")
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError("l1_ratio must be between 0.0 and 1.0")

        self.lambda_ = lambda_
        self.l1_ratio = l1_ratio

    def compute_cost_penalty(self, coefficients: np.ndarray) -> float:
        """
        Compute Elastic Net cost penalty.

        Combines L1 and L2 penalties:
            λ * [l1_ratio * Σ|θ_i| + (1-l1_ratio)/2 * Σθ_i²]

        Args:
            coefficients: Model coefficients

        Returns:
            Elastic Net penalty term
        """
        l1_penalty = np.sum(np.abs(coefficients))
        l2_penalty = np.sum(coefficients ** 2) / 2.0

        return self.lambda_ * (
            self.l1_ratio * l1_penalty +
            (1 - self.l1_ratio) * l2_penalty
        )

    def compute_gradient_penalty(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Compute Elastic Net gradient penalty.

        Combines L1 and L2 gradient penalties:
            λ * [l1_ratio * sign(θ) + (1-l1_ratio) * θ]

        Args:
            coefficients: Model coefficients

        Returns:
            Elastic Net gradient penalty
        """
        l1_gradient = np.sign(coefficients)
        l2_gradient = coefficients

        return self.lambda_ * (
            self.l1_ratio * l1_gradient +
            (1 - self.l1_ratio) * l2_gradient
        )

    def __repr__(self) -> str:
        return (f"ElasticNetRegularizer(lambda_={self.lambda_}, "
                f"l1_ratio={self.l1_ratio})")
