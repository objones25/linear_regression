"""
Linear Regression with Gradient Descent.

A modular implementation featuring:
- Pluggable optimizers (SGD, Momentum, Adam)
- Configurable weight initialization strategies
- Regularization support (L1, L2, Elastic Net)
- Learning rate scheduling (Time-based, Step, Exponential, Cosine)
- Gradient clipping for training stability
- Comprehensive input validation
"""

import numpy as np
from typing import Union, Any, List, Optional
from enum import Enum

from validation import DataValidator
from initializers import WeightInitializer, ZeroInitializer
from optimizers import Optimizer, SGDOptimizer
from regularizers import Regularizer, NoRegularization
from scalers import FeatureScaler, NoScaling
from schedulers import LearningRateScheduler, ConstantLR


class GradientDescentMode(Enum):
    """Enumeration of gradient descent modes."""
    BATCH = "batch"  # Use all data for each update
    STOCHASTIC = "stochastic"  # Use one sample for each update
    MINI_BATCH = "mini_batch"  # Use batch_size samples for each update


class LinearRegression:
    """
    Linear Regression using gradient descent optimization.

    A flexible, modular implementation with:
    - Multiple optimization algorithms (SGD, Momentum, Adam)
    - Batch, mini-batch, and stochastic gradient descent modes
    - Various weight initialization strategies
    - Regularization methods (L1, L2, Elastic Net)
    - Optional feature scaling (standardization, min-max normalization)
    - Learning rate scheduling (time-based, step, exponential, cosine)
    - Gradient clipping for stability
    - Convergence detection
    - Comprehensive validation

    Args:
        optimizer: Optimization algorithm (default: SGDOptimizer with lr=0.01)
        initializer: Weight initialization strategy (default: ZeroInitializer)
        regularizer: Regularization method (default: NoRegularization)
        scaler: Feature scaling strategy (default: NoScaling)
        lr_scheduler: Learning rate scheduler (default: ConstantLR)
        clip_gradient: Maximum gradient norm (default: None, no clipping)
        max_iterations: Maximum training iterations/epochs (default: 1000)
        tolerance: Convergence threshold for cost change (default: 1e-6)
        batch_size: Batch size for mini-batch mode (default: None for batch, 32 for mini-batch)
        mode: Gradient descent mode - 'batch', 'mini_batch', or 'stochastic' (default: 'batch')

    Example - Basic usage with defaults:
        >>> model = LinearRegression()
        >>> model.fit(X_train, y_train)
        >>> costs = model.train(verbose=True)
        >>> predictions = model.predict(X_test)

    Example - Advanced with custom components:
        >>> from optimizers import AdamOptimizer
        >>> from regularizers import L2Regularizer
        >>> from initializers import XavierInitializer
        >>> from scalers import StandardScaler
        >>>
        >>> model = LinearRegression(
        ...     optimizer=AdamOptimizer(learning_rate=0.001),
        ...     initializer=XavierInitializer(),
        ...     regularizer=L2Regularizer(lambda_=0.01),
        ...     scaler=StandardScaler(),
        ...     mode='mini_batch',
        ...     batch_size=64
        ... )
        >>> model.fit(X_train, y_train)
        >>> costs = model.train(verbose=True)
        >>> predictions = model.predict(X_test)
    """

    def __init__(
        self,
        optimizer: Optimizer = None,
        initializer: WeightInitializer = None,
        regularizer: Regularizer = None,
        scaler: FeatureScaler = None,
        lr_scheduler: LearningRateScheduler = None,
        clip_gradient: Optional[float] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        batch_size: Optional[int] = None,
        mode: Union[str, GradientDescentMode] = GradientDescentMode.BATCH
    ):
        """
        Initialize Linear Regression model.

        Args:
            optimizer: Optimization algorithm instance
            initializer: Weight initialization strategy instance
            regularizer: Regularization method instance
            scaler: Feature scaling strategy instance
            lr_scheduler: Learning rate scheduler instance
            clip_gradient: Maximum gradient norm (None for no clipping)
            max_iterations: Maximum training iterations (epochs for mini-batch/stochastic)
            tolerance: Convergence threshold
            batch_size: Batch size for mini-batch gradient descent (None for batch mode)
            mode: Gradient descent mode - 'batch', 'stochastic', or 'mini_batch'
        """
        # Use defaults if not provided
        self.optimizer = optimizer or SGDOptimizer(learning_rate=0.01)
        self.initializer = initializer or ZeroInitializer()
        self.regularizer = regularizer or NoRegularization()
        self.scaler = scaler or NoScaling()

        # Learning rate scheduling (create with optimizer's initial LR if not provided)
        if lr_scheduler is None:
            self.lr_scheduler = ConstantLR(self.optimizer.learning_rate)
        else:
            self.lr_scheduler = lr_scheduler

        # Gradient clipping
        self.clip_gradient = clip_gradient

        # Training hyperparameters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.batch_size = batch_size

        # Convert mode to enum if string
        if isinstance(mode, str):
            self.mode = GradientDescentMode(mode)
        else:
            self.mode = mode

        # Set batch_size based on mode if not specified
        if self.mode == GradientDescentMode.STOCHASTIC:
            self.batch_size = 1
        elif self.mode == GradientDescentMode.MINI_BATCH and self.batch_size is None:
            self.batch_size = 32  # Default mini-batch size

        # Data storage
        self.X = None
        self.y = None

        # Model parameters
        self._intercept: float = None
        self._coefficients: np.ndarray = None
        self._is_fitted = False

    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]):
        """
        Fit the model to training data.

        Validates input data, applies feature scaling if configured,
        initializes weights, and prepares model for training.

        Args:
            X: Training features (n_samples, n_features)
            y: Training targets (n_samples,)

        Returns:
            self (for method chaining)

        Raises:
            TypeError: If X or y cannot be converted to numeric arrays
            ValueError: If data quality or shape validation fails
        """
        # Validate data
        X_validated, y_validated = DataValidator.validate_all(X, y)

        # Fit scaler and transform features
        X_scaled = self.scaler.fit_transform(X_validated)

        # Store scaled data
        self.X, self.y = X_scaled, y_validated

        # Initialize weights
        n_features = self.X.shape[1]
        self._intercept, self._coefficients = self.initializer.initialize(n_features)

        # Initialize optimizer state
        self.optimizer.initialize(n_features)

        # Mark as fitted
        self._is_fitted = True

        return self

    def calculate_cost(
        self,
        X: Union[np.ndarray, Any] = None,
        y: Union[np.ndarray, Any] = None
    ) -> float:
        """
        Calculate the cost function (MSE/2 + regularization).

        Can use stored training data or evaluate on provided data.

        Args:
            X: Feature matrix (optional, uses stored data if None)
            y: Target vector (optional, uses stored data if None)

        Returns:
            Cost value (scalar)

        Raises:
            ValueError: If model not fitted or data not available
        """
        X_use, y_use = self._get_data_for_computation(X, y)

        if self._coefficients is None or self._intercept is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Compute predictions and residuals
        predictions = self._intercept + self._coefficients @ X_use.T
        residuals = predictions - y_use

        # MSE/2 base cost
        mse_cost = np.mean(residuals ** 2) / 2.0

        # Add regularization penalty
        reg_penalty = self.regularizer.compute_cost_penalty(self._coefficients)

        return mse_cost + reg_penalty

    def calculate_gradient(
        self,
        X: Union[np.ndarray, Any] = None,
        y: Union[np.ndarray, Any] = None
    ) -> tuple[float, np.ndarray]:
        """
        Calculate gradients of the cost function.

        Can use stored training data or evaluate on provided data.

        Args:
            X: Feature matrix (optional, uses stored data if None)
            y: Target vector (optional, uses stored data if None)

        Returns:
            Tuple of (gradient_intercept, gradient_coefficients)

        Raises:
            ValueError: If model not fitted or data not available
        """
        X_use, y_use = self._get_data_for_computation(X, y)

        if self._coefficients is None or self._intercept is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Compute predictions and residuals
        predictions = self._intercept + self._coefficients @ X_use.T
        residuals = predictions - y_use

        # Base gradients
        gradient_intercept = np.mean(residuals)
        gradient_coefficients = np.mean(residuals[:, np.newaxis] * X_use, axis=0)

        # Add regularization penalty to coefficient gradient
        reg_gradient = self.regularizer.compute_gradient_penalty(self._coefficients)
        gradient_coefficients += reg_gradient

        return gradient_intercept, gradient_coefficients

    def update_coefficients(self) -> tuple[float, np.ndarray]:
        """
        Update model parameters using the optimizer.

        Uses stored training data to compute gradients and update weights
        according to the selected optimization algorithm. Applies gradient
        clipping if configured.

        Returns:
            Tuple of (new_intercept, new_coefficients)

        Raises:
            ValueError: If model not fitted
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        # Calculate gradients
        grad_intercept, grad_coefficients = self.calculate_gradient()

        # Apply gradient clipping if configured
        if self.clip_gradient is not None:
            grad_intercept, grad_coefficients = self._clip_gradients(
                grad_intercept, grad_coefficients
            )

        # Update using optimizer
        self._coefficients, self._intercept = self.optimizer.update(
            self._coefficients,
            self._intercept,
            grad_coefficients,
            grad_intercept
        )

        return self._intercept, self._coefficients

    def _clip_gradients(
        self,
        grad_intercept: float,
        grad_coefficients: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """
        Clip gradients by global norm to prevent exploding gradients.

        Args:
            grad_intercept: Gradient for intercept
            grad_coefficients: Gradient for coefficients

        Returns:
            Tuple of clipped (grad_intercept, grad_coefficients)
        """
        # Compute global norm of all gradients
        grad_norm = np.sqrt(grad_intercept ** 2 + np.sum(grad_coefficients ** 2))

        # Clip if norm exceeds threshold
        if grad_norm > self.clip_gradient:
            scale = self.clip_gradient / grad_norm
            grad_intercept = grad_intercept * scale
            grad_coefficients = grad_coefficients * scale

        return grad_intercept, grad_coefficients

    def train(self, verbose: bool = False) -> List[float]:
        """
        Train the model using gradient descent.

        Supports batch, mini-batch, and stochastic gradient descent modes.
        Iteratively updates weights until convergence or max iterations reached.

        Args:
            verbose: If True, print progress information

        Returns:
            List of cost values per epoch

        Raises:
            ValueError: If model not fitted
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        costs = []
        prev_cost = float('inf')

        if self.mode == GradientDescentMode.BATCH:
            # Batch gradient descent - use all data
            for iteration in range(self.max_iterations):
                # Update learning rate according to schedule
                scheduled_lr = self.lr_scheduler.step(iteration)
                self.optimizer.learning_rate = scheduled_lr

                # Calculate current cost
                current_cost = self.calculate_cost()
                costs.append(current_cost)

                # Check for convergence
                if abs(prev_cost - current_cost) < self.tolerance:
                    if verbose:
                        print(f"Converged after {iteration + 1} iterations")
                    break

                # Update coefficients using all data
                self.update_coefficients()
                prev_cost = current_cost

                # Print progress
                if verbose and (iteration + 1) % 100 == 0:
                    print(f"Iteration {iteration + 1}: Cost = {current_cost:.6f}, LR = {scheduled_lr:.6f}")

            if verbose and iteration == self.max_iterations - 1:
                print(f"Reached maximum iterations ({self.max_iterations})")

        else:
            # Mini-batch or stochastic gradient descent
            n_samples = self.X.shape[0]

            for epoch in range(self.max_iterations):
                # Update learning rate according to schedule
                scheduled_lr = self.lr_scheduler.step(epoch)
                self.optimizer.learning_rate = scheduled_lr

                # Shuffle data at the start of each epoch
                indices = np.random.permutation(n_samples)
                X_shuffled = self.X[indices]
                y_shuffled = self.y[indices]

                # Iterate through mini-batches
                for start_idx in range(0, n_samples, self.batch_size):
                    end_idx = min(start_idx + self.batch_size, n_samples)
                    X_batch = X_shuffled[start_idx:end_idx]
                    y_batch = y_shuffled[start_idx:end_idx]

                    # Calculate gradient on batch
                    grad_intercept, grad_coefficients = self.calculate_gradient(X_batch, y_batch)

                    # Apply gradient clipping if configured
                    if self.clip_gradient is not None:
                        grad_intercept, grad_coefficients = self._clip_gradients(
                            grad_intercept, grad_coefficients
                        )

                    # Update using optimizer
                    self._coefficients, self._intercept = self.optimizer.update(
                        self._coefficients,
                        self._intercept,
                        grad_coefficients,
                        grad_intercept
                    )

                # Calculate cost after each epoch
                current_cost = self.calculate_cost()
                costs.append(current_cost)

                # Check for convergence
                if abs(prev_cost - current_cost) < self.tolerance:
                    if verbose:
                        print(f"Converged after {epoch + 1} epochs")
                    break

                prev_cost = current_cost

                # Print progress
                if verbose and (epoch + 1) % 10 == 0:
                    mode_name = self.mode.value.replace('_', '-')
                    print(f"Epoch {epoch + 1}: Cost = {current_cost:.6f}, LR = {scheduled_lr:.6f} (mode: {mode_name})")

            if verbose and epoch == self.max_iterations - 1:
                print(f"Reached maximum epochs ({self.max_iterations})")

        return costs

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """
        Make predictions on new data.

        Applies the same feature scaling that was used during training.

        Args:
            X: Feature matrix for prediction (n_samples, n_features)

        Returns:
            Predictions as 1D array (n_samples,)

        Raises:
            ValueError: If model not fitted or feature count mismatch
            TypeError: If X cannot be converted to numeric array
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        # Validate input (dummy y for validation function)
        X_validated, _ = DataValidator.validate_and_convert(X, np.array([0]))

        # Check feature count (before scaling)
        if X_validated.shape[1] != self._coefficients.shape[0]:
            raise ValueError(
                f"X has {X_validated.shape[1]} features, but model was trained "
                f"on {self._coefficients.shape[0]} features."
            )

        # Apply the same scaling as training data
        X_scaled = self.scaler.transform(X_validated)

        # Make predictions
        return self._intercept + self._coefficients @ X_scaled.T

    def _get_data_for_computation(
        self,
        X: Union[np.ndarray, Any] = None,
        y: Union[np.ndarray, Any] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get data for computation - either provided or stored.

        Helper method to support flexible data handling in cost/gradient calculations.
        Applies feature scaling if using provided data.

        Args:
            X: Optional feature matrix
            y: Optional target vector

        Returns:
            Tuple of (X, y) as validated and scaled numpy arrays

        Raises:
            ValueError: If no data available or incomplete data provided
        """
        if X is None and y is None:
            # Use stored data (already scaled)
            if self.X is None or self.y is None:
                raise ValueError("No data available. Call fit() first or provide X, y.")
            return self.X, self.y
        elif X is not None and y is not None:
            # Use provided data (validate and scale)
            X_validated, y_validated = DataValidator.validate_and_convert(X, y)
            X_scaled = self.scaler.transform(X_validated)
            return X_scaled, y_validated
        else:
            raise ValueError("Must provide both X and y, or neither.")

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"LinearRegression(\n"
            f"  optimizer={self.optimizer},\n"
            f"  initializer={self.initializer},\n"
            f"  regularizer={self.regularizer},\n"
            f"  scaler={self.scaler},\n"
            f"  lr_scheduler={self.lr_scheduler},\n"
            f"  clip_gradient={self.clip_gradient},\n"
            f"  mode={self.mode.value},\n"
            f"  batch_size={self.batch_size},\n"
            f"  max_iterations={self.max_iterations},\n"
            f"  tolerance={self.tolerance},\n"
            f"  fitted={self._is_fitted}\n"
            f")"
        )
