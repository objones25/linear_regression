"""
Learning rate scheduling strategies for adaptive training.

Provides different methods to adjust learning rate during training
for improved convergence and optimization performance.
"""

import numpy as np
from abc import ABC, abstractmethod


class LearningRateScheduler(ABC):
    """
    Abstract base class for learning rate scheduling strategies.

    Learning rate schedules adjust the learning rate during training to:
    - Start with large steps for fast initial progress
    - Gradually reduce step size for fine-tuning
    - Improve convergence to better local minima
    """

    def __init__(self, initial_learning_rate: float):
        """
        Initialize learning rate scheduler.

        Args:
            initial_learning_rate: Starting learning rate
        """
        self.initial_learning_rate = initial_learning_rate
        self.current_learning_rate = initial_learning_rate

    @abstractmethod
    def step(self, iteration: int) -> float:
        """
        Compute learning rate for the given iteration.

        Args:
            iteration: Current training iteration/epoch (0-indexed)

        Returns:
            Learning rate for this iteration
        """
        pass

    def reset(self):
        """Reset scheduler to initial state."""
        self.current_learning_rate = self.initial_learning_rate

    def __repr__(self) -> str:
        """String representation of the scheduler."""
        return f"{self.__class__.__name__}(initial_lr={self.initial_learning_rate})"


class ConstantLR(LearningRateScheduler):
    """
    Constant learning rate (no scheduling).

    Maintains the same learning rate throughout training.
    Useful as a baseline or when no scheduling is desired.

    Example:
        >>> scheduler = ConstantLR(learning_rate=0.01)
        >>> lr = scheduler.step(100)  # Returns 0.01
    """

    def step(self, iteration: int) -> float:
        """
        Return constant learning rate.

        Args:
            iteration: Current training iteration (unused)

        Returns:
            Constant learning rate
        """
        return self.current_learning_rate


class TimeBasedDecay(LearningRateScheduler):
    """
    Time-based learning rate decay.

    Reduces learning rate according to:
        lr = lr0 / (1 + decay * iteration)

    This creates a smooth, gradual decay that slows down over time.

    Args:
        initial_learning_rate: Starting learning rate
        decay: Decay rate (typical values: 0.001 - 0.1)

    Example:
        >>> scheduler = TimeBasedDecay(learning_rate=0.1, decay=0.01)
        >>> scheduler.step(0)    # 0.1
        >>> scheduler.step(10)   # ~0.091
        >>> scheduler.step(100)  # ~0.05
    """

    def __init__(self, initial_learning_rate: float, decay: float = 0.01):
        """
        Initialize time-based decay scheduler.

        Args:
            initial_learning_rate: Starting learning rate
            decay: Decay rate (higher = faster decay)
        """
        super().__init__(initial_learning_rate)
        self.decay = decay

    def step(self, iteration: int) -> float:
        """
        Compute decayed learning rate.

        Args:
            iteration: Current training iteration

        Returns:
            Decayed learning rate
        """
        self.current_learning_rate = self.initial_learning_rate / (1.0 + self.decay * iteration)
        return self.current_learning_rate

    def __repr__(self) -> str:
        """String representation of the scheduler."""
        return f"TimeBasedDecay(initial_lr={self.initial_learning_rate}, decay={self.decay})"


class StepDecay(LearningRateScheduler):
    """
    Step-based learning rate decay.

    Reduces learning rate by a factor at fixed intervals:
        lr = lr0 * drop_rate^floor(iteration / step_size)

    Creates discrete "steps" in the learning rate schedule.

    Args:
        initial_learning_rate: Starting learning rate
        step_size: Number of iterations per step
        drop_rate: Multiplicative factor (typical: 0.5 or 0.1)

    Example:
        >>> scheduler = StepDecay(learning_rate=0.1, step_size=100, drop_rate=0.5)
        >>> scheduler.step(0)     # 0.1
        >>> scheduler.step(50)    # 0.1 (same)
        >>> scheduler.step(100)   # 0.05 (dropped)
        >>> scheduler.step(200)   # 0.025 (dropped again)
    """

    def __init__(
        self,
        initial_learning_rate: float,
        step_size: int = 100,
        drop_rate: float = 0.5
    ):
        """
        Initialize step decay scheduler.

        Args:
            initial_learning_rate: Starting learning rate
            step_size: Number of iterations between drops
            drop_rate: Factor to multiply learning rate by at each step
        """
        super().__init__(initial_learning_rate)
        self.step_size = step_size
        self.drop_rate = drop_rate

    def step(self, iteration: int) -> float:
        """
        Compute stepped learning rate.

        Args:
            iteration: Current training iteration

        Returns:
            Stepped learning rate
        """
        num_drops = iteration // self.step_size
        self.current_learning_rate = self.initial_learning_rate * (self.drop_rate ** num_drops)
        return self.current_learning_rate

    def __repr__(self) -> str:
        """String representation of the scheduler."""
        return (f"StepDecay(initial_lr={self.initial_learning_rate}, "
                f"step_size={self.step_size}, drop_rate={self.drop_rate})")


class ExponentialDecay(LearningRateScheduler):
    """
    Exponential learning rate decay.

    Reduces learning rate exponentially:
        lr = lr0 * exp(-decay * iteration)

    Creates smooth, continuous exponential decay.

    Args:
        initial_learning_rate: Starting learning rate
        decay: Decay rate (typical values: 0.001 - 0.1)

    Example:
        >>> scheduler = ExponentialDecay(learning_rate=0.1, decay=0.01)
        >>> scheduler.step(0)    # 0.1
        >>> scheduler.step(50)   # ~0.061
        >>> scheduler.step(100)  # ~0.037
    """

    def __init__(self, initial_learning_rate: float, decay: float = 0.01):
        """
        Initialize exponential decay scheduler.

        Args:
            initial_learning_rate: Starting learning rate
            decay: Decay rate (higher = faster decay)
        """
        super().__init__(initial_learning_rate)
        self.decay = decay

    def step(self, iteration: int) -> float:
        """
        Compute exponentially decayed learning rate.

        Args:
            iteration: Current training iteration

        Returns:
            Exponentially decayed learning rate
        """
        self.current_learning_rate = self.initial_learning_rate * np.exp(-self.decay * iteration)
        return self.current_learning_rate

    def __repr__(self) -> str:
        """String representation of the scheduler."""
        return f"ExponentialDecay(initial_lr={self.initial_learning_rate}, decay={self.decay})"


class CosineAnnealingLR(LearningRateScheduler):
    """
    Cosine annealing learning rate schedule.

    Reduces learning rate following a cosine curve:
        lr = lr_min + (lr0 - lr_min) * (1 + cos(π * iteration / T_max)) / 2

    Provides smooth decay with slower reduction near the end.

    Args:
        initial_learning_rate: Starting learning rate
        T_max: Maximum number of iterations (period)
        eta_min: Minimum learning rate

    Example:
        >>> scheduler = CosineAnnealingLR(learning_rate=0.1, T_max=100)
        >>> scheduler.step(0)    # 0.1 (max)
        >>> scheduler.step(50)   # 0.05 (middle)
        >>> scheduler.step(100)  # 0.0 (min)
    """

    def __init__(
        self,
        initial_learning_rate: float,
        T_max: int,
        eta_min: float = 0.0
    ):
        """
        Initialize cosine annealing scheduler.

        Args:
            initial_learning_rate: Starting learning rate
            T_max: Maximum number of iterations (one period)
            eta_min: Minimum learning rate
        """
        super().__init__(initial_learning_rate)
        self.T_max = T_max
        self.eta_min = eta_min

    def step(self, iteration: int) -> float:
        """
        Compute cosine annealed learning rate.

        Args:
            iteration: Current training iteration

        Returns:
            Cosine annealed learning rate
        """
        self.current_learning_rate = (
            self.eta_min +
            (self.initial_learning_rate - self.eta_min) *
            (1 + np.cos(np.pi * iteration / self.T_max)) / 2
        )
        return self.current_learning_rate

    def __repr__(self) -> str:
        """String representation of the scheduler."""
        return (f"CosineAnnealingLR(initial_lr={self.initial_learning_rate}, "
                f"T_max={self.T_max}, eta_min={self.eta_min})")
