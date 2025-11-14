import numpy as np
import warnings
from typing import Union, Any

class LinearRegression:
    def __init__(self, X: Union[np.ndarray, Any] = None, y: Union[np.ndarray, Any] = None, 
                 learning_rate: float = 0.01, max_iterations: int = 1000, tolerance: float = 1e-6):
        # Store hyperparameters
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
        # Initialize data storage
        self.X = None
        self.y = None
        self._intercept: float = None
        self._coefficients: np.ndarray = None
        self._is_fitted = False
        
        # If data provided, validate and store
        if X is not None and y is not None:
            self.fit(X, y)
        elif X is not None or y is not None:
            raise ValueError("Must provide both X and y, or neither.")
    
    def fit(self, X: Union[np.ndarray, Any], y: Union[np.ndarray, Any]):
        """Fit the model to data (validates and stores)."""
        # Convert to numpy arrays and validate inputs
        X, y = self._validate_and_convert_inputs(X, y)
        
        # Critical validations (raise errors)
        self._validate_data_quality(X, y)
        self._validate_shapes_and_structure(X, y)
        
        # Advisory validations (issue warnings)
        self._validate_mathematical_properties(X)
        self._validate_statistical_properties(X, y)
        
        # Store validated data
        self.X = X
        self.y = y
        
        # Initialize coefficients
        self._initialize_coefficients()
        self._is_fitted = True
        
        return self

    def _initialize_coefficients(self):
        # Initialize coefficients with zeros
        self._coefficients = np.zeros(self.X.shape[1])
        self._intercept = 0

    def calculate_cost(self, X: Union[np.ndarray, Any] = None, y: Union[np.ndarray, Any] = None):
        """Calculate cost using stored data or provided data."""
        X_use, y_use = self._get_data_for_computation(X, y)
        
        if self._coefficients is None or self._intercept is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        predictions = self._intercept + self._coefficients @ X_use.T
        residuals = predictions - y_use
        return np.mean(residuals ** 2) / 2

    def calculate_gradient(self, X: Union[np.ndarray, Any] = None, y: Union[np.ndarray, Any] = None):
        """Calculate gradient using stored data or provided data."""
        X_use, y_use = self._get_data_for_computation(X, y)
        
        if self._coefficients is None or self._intercept is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        predictions = self._intercept + self._coefficients @ X_use.T
        residuals = predictions - y_use
        gradient_intercept = np.mean(residuals)
        gradient_coefficients = np.mean(residuals[:, np.newaxis] * X_use, axis=0)
        return gradient_intercept, gradient_coefficients
    
    def update_coefficients(self):
        """Update coefficients using stored data and learning rate."""
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        gradient_intercept, gradient_coefficients = self.calculate_gradient()
        self._coefficients -= self.learning_rate * gradient_coefficients
        self._intercept -= self.learning_rate * gradient_intercept
    
        return self._intercept, self._coefficients
    
    def train(self, verbose: bool = False):
        """Train the model using gradient descent."""
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        costs = []
        prev_cost = float('inf')
        
        for iteration in range(self.max_iterations):
            # Calculate current cost
            current_cost = self.calculate_cost()
            costs.append(current_cost)
            
            # Check for convergence
            if abs(prev_cost - current_cost) < self.tolerance:
                if verbose:
                    print(f"Converged after {iteration + 1} iterations")
                break
            
            # Update coefficients
            self.update_coefficients()
            prev_cost = current_cost
            
            # Print progress
            if verbose and (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}: Cost = {current_cost:.6f}")
        
        if verbose and iteration == self.max_iterations - 1:
            print(f"Reached maximum iterations ({self.max_iterations})")
        
        return costs
    
    def predict(self, X: Union[np.ndarray, Any]):
        """Make predictions on new data."""
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X = self._validate_and_convert_inputs(X, np.array([0]))[0]  # Dummy y for validation
        
        if X.shape[1] != self._coefficients.shape[0]:
            raise ValueError(f"X has {X.shape[1]} features, but model was trained on {self._coefficients.shape[0]} features.")
        
        return self._intercept + self._coefficients @ X.T
    
    def _get_data_for_computation(self, X: Union[np.ndarray, Any] = None, y: Union[np.ndarray, Any] = None):
        """Get data for computation - either provided or stored."""
        if X is None and y is None:
            # Use stored data
            if self.X is None or self.y is None:
                raise ValueError("No data available. Call fit() first or provide X, y.")
            return self.X, self.y
        elif X is not None and y is not None:
            # Use provided data (validate but don't store)
            return self._validate_and_convert_inputs(X, y)
        else:
            raise ValueError("Must provide both X and y, or neither.")
    
    def _validate_and_convert_inputs(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Convert inputs to numpy arrays and validate basic types."""
        try:
            X = np.asarray(X, dtype=float)
        except (ValueError, TypeError) as e:
            raise TypeError(f"X cannot be converted to a numeric numpy array: {e}")
        
        try:
            y = np.asarray(y, dtype=float)
        except (ValueError, TypeError) as e:
            raise TypeError(f"y cannot be converted to a numeric numpy array: {e}")
        
        return X, y
    
    def _validate_data_quality(self, X: np.ndarray, y: np.ndarray) -> None:
        """Validate data quality - raise errors for critical issues."""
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
    
    def _validate_shapes_and_structure(self, X: np.ndarray, y: np.ndarray) -> None:
        """Validate array shapes and structure - raise errors for incompatible shapes."""
        if y.ndim != 1:
            raise ValueError("y must be a 1D vector")
        if X.ndim != 2:
            raise ValueError("X must be a 2D matrix")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if X.shape[1] < 1:
            raise ValueError("X must have at least one column")
    
    def _validate_mathematical_properties(self, X: np.ndarray) -> None:
        """Validate mathematical properties - issue warnings for potential issues."""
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
                f"X has {len(zero_var_cols)} constant columns (zero variance) at indices {zero_var_cols.tolist()}. "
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
    
    def _validate_statistical_properties(self, X: np.ndarray, y: np.ndarray) -> None:
        """Validate statistical properties - issue warnings for potential issues."""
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
