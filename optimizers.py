"""
Optimization algorithms for linear regression.

Provides various gradient descent optimizers including vanilla SGD,
momentum-based methods, and adaptive learning rate algorithms.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple


class Optimizer(ABC):
    """
    Abstract base class for optimization algorithms.

    All optimizers manage their own learning rate and state (momentum, adaptive rates, etc.)
    and implement the update method to compute new weights given gradients.
    """

    def __init__(self, learning_rate: float = 0.01):
        """
        Initialize the optimizer.

        Args:
            learning_rate: Step size for parameter updates
        """
        self.learning_rate = learning_rate
        self._initialized = False

    @abstractmethod
    def initialize(self, n_features: int) -> None:
        """
        Initialize optimizer state (momentum, adaptive moments, etc.).

        Called once when the model is fitted with data.

        Args:
            n_features: Number of features in the model
        """
        pass

    @abstractmethod
    def update(
        self,
        coefficients: np.ndarray,
        intercept: float,
        grad_coefficients: np.ndarray,
        grad_intercept: float
    ) -> Tuple[np.ndarray, float]:
        """
        Compute updated weights given current weights and gradients.

        Args:
            coefficients: Current coefficient values
            intercept: Current intercept value
            grad_coefficients: Gradient of coefficients
            grad_intercept: Gradient of intercept

        Returns:
            Tuple of (updated_coefficients, updated_intercept)
        """
        pass

    def get_learning_rate(self) -> float:
        """
        Get the current learning rate.

        Returns:
            Current learning rate (may be adaptive)
        """
        return self.learning_rate

    def __repr__(self) -> str:
        """String representation of the optimizer."""
        return f"{self.__class__.__name__}(learning_rate={self.learning_rate})"


class SGDOptimizer(Optimizer):
    """
    Gradient Descent optimizer with fixed learning rate.

    Vanilla gradient descent update rule:
        θ = θ - learning_rate * gradient

    This optimizer works with batch, mini-batch, or stochastic gradient descent
    depending on how gradients are computed in the training loop. The optimizer
    itself only performs the weight update given a gradient.

    Note: The term "SGD" here refers to the update rule. To use actual stochastic
    or mini-batch gradient descent, modify the train() method in LinearRegression
    to compute gradients on batches of data instead of the full dataset.

    Args:
        learning_rate: Step size for parameter updates (default: 0.01)

    Example:
        >>> optimizer = SGDOptimizer(learning_rate=0.01)
        >>> optimizer.initialize(n_features=3)
        >>> coef, intercept = optimizer.update(coef, intercept, grad_coef, grad_intercept)
    """

    def initialize(self, n_features: int) -> None:
        """
        Initialize SGD optimizer (no state needed).

        Args:
            n_features: Number of features
        """
        self._initialized = True

    def update(
        self,
        coefficients: np.ndarray,
        intercept: float,
        grad_coefficients: np.ndarray,
        grad_intercept: float
    ) -> Tuple[np.ndarray, float]:
        """
        Perform vanilla gradient descent update.

        Args:
            coefficients: Current coefficients
            intercept: Current intercept
            grad_coefficients: Gradient of coefficients
            grad_intercept: Gradient of intercept

        Returns:
            (updated_coefficients, updated_intercept)
        """
        new_coefficients = coefficients - self.learning_rate * grad_coefficients
        new_intercept = intercept - self.learning_rate * grad_intercept
        return new_coefficients, new_intercept


class MomentumOptimizer(Optimizer):
    """
    Gradient Descent with Momentum.

    Adds a velocity term that accumulates gradients from previous steps,
    helping to:
    - Accelerate convergence in consistent directions
    - Dampen oscillations
    - Escape shallow local minima

    Update rule:
        v = momentum * v + learning_rate * gradient
        θ = θ - v

    Args:
        learning_rate: Step size for parameter updates (default: 0.01)
        momentum: Momentum coefficient, typically 0.9 (default: 0.9)

    Example:
        >>> optimizer = MomentumOptimizer(learning_rate=0.01, momentum=0.9)
        >>> optimizer.initialize(n_features=3)
        >>> coef, intercept = optimizer.update(coef, intercept, grad_coef, grad_intercept)
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9):
        """
        Initialize Momentum optimizer.

        Args:
            learning_rate: Step size for parameter updates
            momentum: Momentum coefficient (0 to 1)
        """
        super().__init__(learning_rate)
        self.momentum = momentum
        self.velocity_coefficients = None
        self.velocity_intercept = None

    def initialize(self, n_features: int) -> None:
        """
        Initialize velocity terms to zero.

        Args:
            n_features: Number of features
        """
        self.velocity_coefficients = np.zeros(n_features)
        self.velocity_intercept = 0.0
        self._initialized = True

    def update(
        self,
        coefficients: np.ndarray,
        intercept: float,
        grad_coefficients: np.ndarray,
        grad_intercept: float
    ) -> Tuple[np.ndarray, float]:
        """
        Perform momentum-based gradient descent update.

        Args:
            coefficients: Current coefficients
            intercept: Current intercept
            grad_coefficients: Gradient of coefficients
            grad_intercept: Gradient of intercept

        Returns:
            (updated_coefficients, updated_intercept)
        """
        # Update velocities
        self.velocity_coefficients = (
            self.momentum * self.velocity_coefficients +
            self.learning_rate * grad_coefficients
        )
        self.velocity_intercept = (
            self.momentum * self.velocity_intercept +
            self.learning_rate * grad_intercept
        )

        # Update parameters
        new_coefficients = coefficients - self.velocity_coefficients
        new_intercept = intercept - self.velocity_intercept

        return new_coefficients, new_intercept

    def __repr__(self) -> str:
        return (f"MomentumOptimizer(learning_rate={self.learning_rate}, "
                f"momentum={self.momentum})")


class AdamOptimizer(Optimizer):
    """
    Adam (Adaptive Moment Estimation) optimizer.

    Combines ideas from momentum (first moment) and RMSProp (second moment)
    to provide adaptive learning rates for each parameter.

    Features:
    - Per-parameter adaptive learning rates
    - Momentum to accelerate convergence
    - Bias correction for moment estimates
    - Works well with sparse gradients

    Update rule:
        m = beta1 * m + (1 - beta1) * gradient          # First moment
        v = beta2 * v + (1 - beta2) * gradient²         # Second moment
        m_hat = m / (1 - beta1^t)                       # Bias correction
        v_hat = v / (1 - beta2^t)                       # Bias correction
        θ = θ - learning_rate * m_hat / (sqrt(v_hat) + epsilon)

    Args:
        learning_rate: Step size for parameter updates (default: 0.001)
        beta1: Exponential decay rate for first moment (default: 0.9)
        beta2: Exponential decay rate for second moment (default: 0.999)
        epsilon: Small constant for numerical stability (default: 1e-8)

    Reference:
        "Adam: A Method for Stochastic Optimization" - Kingma & Ba, 2015

    Example:
        >>> optimizer = AdamOptimizer(learning_rate=0.001)
        >>> optimizer.initialize(n_features=3)
        >>> coef, intercept = optimizer.update(coef, intercept, grad_coef, grad_intercept)
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8
    ):
        """
        Initialize Adam optimizer.

        Args:
            learning_rate: Step size for parameter updates
            beta1: Exponential decay rate for first moment
            beta2: Exponential decay rate for second moment
            epsilon: Small constant for numerical stability
        """
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # Moment estimates
        self.m_coefficients = None
        self.v_coefficients = None
        self.m_intercept = None
        self.v_intercept = None

        # Time step for bias correction
        self.t = 0

    def initialize(self, n_features: int) -> None:
        """
        Initialize moment estimates to zero.

        Args:
            n_features: Number of features
        """
        self.m_coefficients = np.zeros(n_features)
        self.v_coefficients = np.zeros(n_features)
        self.m_intercept = 0.0
        self.v_intercept = 0.0
        self.t = 0
        self._initialized = True

    def update(
        self,
        coefficients: np.ndarray,
        intercept: float,
        grad_coefficients: np.ndarray,
        grad_intercept: float
    ) -> Tuple[np.ndarray, float]:
        """
        Perform Adam optimization update.

        Args:
            coefficients: Current coefficients
            intercept: Current intercept
            grad_coefficients: Gradient of coefficients
            grad_intercept: Gradient of intercept

        Returns:
            (updated_coefficients, updated_intercept)
        """
        # Increment time step
        self.t += 1

        # Update first moment estimates (momentum)
        self.m_coefficients = (
            self.beta1 * self.m_coefficients +
            (1 - self.beta1) * grad_coefficients
        )
        self.m_intercept = (
            self.beta1 * self.m_intercept +
            (1 - self.beta1) * grad_intercept
        )

        # Update second moment estimates (RMSProp)
        self.v_coefficients = (
            self.beta2 * self.v_coefficients +
            (1 - self.beta2) * (grad_coefficients ** 2)
        )
        self.v_intercept = (
            self.beta2 * self.v_intercept +
            (1 - self.beta2) * (grad_intercept ** 2)
        )

        # Compute bias-corrected moment estimates
        m_hat_coef = self.m_coefficients / (1 - self.beta1 ** self.t)
        m_hat_intercept = self.m_intercept / (1 - self.beta1 ** self.t)
        v_hat_coef = self.v_coefficients / (1 - self.beta2 ** self.t)
        v_hat_intercept = self.v_intercept / (1 - self.beta2 ** self.t)

        # Update parameters
        new_coefficients = coefficients - (
            self.learning_rate * m_hat_coef / (np.sqrt(v_hat_coef) + self.epsilon)
        )
        new_intercept = intercept - (
            self.learning_rate * m_hat_intercept / (np.sqrt(v_hat_intercept) + self.epsilon)
        )

        return new_coefficients, new_intercept

    def __repr__(self) -> str:
        return (f"AdamOptimizer(learning_rate={self.learning_rate}, "
                f"beta1={self.beta1}, beta2={self.beta2}, epsilon={self.epsilon})")
