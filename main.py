#!/usr/bin/env python3
"""
Example usage of the modular Linear Regression implementation.

Demonstrates various features including:
- Different optimizers (SGD, Momentum, Adam)
- Different initializers (Zero, Xavier, He)
- Regularization (L1, L2, Elastic Net)
- Gradient descent modes (batch, mini-batch, stochastic)
- Feature scaling (Standard, MinMax)
- Learning rate scheduling (Time-based, Step, Exponential, Cosine)
- Gradient clipping for stability
"""

import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression
from optimizers import SGDOptimizer, MomentumOptimizer, AdamOptimizer
from initializers import ZeroInitializer, XavierInitializer, HeInitializer
from regularizers import L2Regularizer, L1Regularizer, ElasticNetRegularizer
from scalers import StandardScaler, MinMaxScaler
from schedulers import TimeBasedDecay, StepDecay, ExponentialDecay


def example_basic_usage():
    """Example 1: Basic usage with defaults."""
    print("=" * 60)
    print("Example 1: Basic Usage with Defaults")
    print("=" * 60)

    # Generate simple linear data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 3 + 2*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(100)

    # Create and train model with defaults
    model = LinearRegression()
    model.fit(X, y)
    costs = model.train(verbose=True)

    # Make predictions
    predictions = model.predict(X[:5])

    print(f"\nFinal coefficients: {model._coefficients}")
    print(f"Final intercept: {model._intercept:.4f}")
    print(f"First 5 predictions: {predictions}")
    print()


def example_with_adam_optimizer():
    """Example 2: Using Adam optimizer with L2 regularization."""
    print("=" * 60)
    print("Example 2: Adam Optimizer + L2 Regularization")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(100, 3)
    y = 1.5 + 2*X[:, 0] - 1*X[:, 1] + 0.5*X[:, 2] + 0.1*np.random.randn(100)

    # Create model with Adam and L2 regularization
    model = LinearRegression(
        optimizer=AdamOptimizer(learning_rate=0.01),
        regularizer=L2Regularizer(lambda_=0.1),
        max_iterations=500
    )

    model.fit(X, y)
    costs = model.train(verbose=True)

    print(f"\nFinal coefficients: {model._coefficients}")
    print(f"Final intercept: {model._intercept:.4f}")
    print()


def example_mini_batch_training():
    """Example 3: Mini-batch gradient descent."""
    print("=" * 60)
    print("Example 3: Mini-Batch Gradient Descent")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(200, 2)
    y = 2 + 3*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(200)

    # Create model with mini-batch mode
    model = LinearRegression(
        optimizer=MomentumOptimizer(learning_rate=0.01, momentum=0.9),
        mode='mini_batch',
        batch_size=32,
        max_iterations=50
    )

    model.fit(X, y)
    costs = model.train(verbose=True)

    print(f"\nFinal coefficients: {model._coefficients}")
    print(f"Final intercept: {model._intercept:.4f}")
    print()


def example_comparing_optimizers():
    """Example 4: Compare different optimizers."""
    print("=" * 60)
    print("Example 4: Comparing Different Optimizers")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 1 + 2*X[:, 0] + 3*X[:, 1] + 0.1*np.random.randn(100)

    optimizers = [
        ("SGD", SGDOptimizer(learning_rate=0.01)),
        ("Momentum", MomentumOptimizer(learning_rate=0.01, momentum=0.9)),
        ("Adam", AdamOptimizer(learning_rate=0.01))
    ]

    results = {}

    for name, optimizer in optimizers:
        model = LinearRegression(optimizer=optimizer, max_iterations=500)
        model.fit(X, y)
        costs = model.train(verbose=False)
        results[name] = {
            'costs': costs,
            'iterations': len(costs),
            'final_cost': costs[-1]
        }
        print(f"{name:10} - Iterations: {len(costs):3}, Final cost: {costs[-1]:.6f}")

    print()
    return results


def example_regularization_comparison():
    """Example 5: Compare regularization methods."""
    print("=" * 60)
    print("Example 5: Comparing Regularization Methods")
    print("=" * 60)

    # Generate data with potential overfitting
    np.random.seed(42)
    X = np.random.randn(30, 10)  # 30 samples, 10 features (high dimensional)
    true_coeffs = np.array([2, -1, 0, 0, 1.5, 0, 0, -0.5, 0, 0])  # Sparse coefficients
    y = 1 + X @ true_coeffs + 0.1*np.random.randn(30)

    regularizers = [
        ("No Regularization", None),
        ("L2 (Ridge)", L2Regularizer(lambda_=0.1)),
        ("L1 (Lasso)", L1Regularizer(lambda_=0.1)),
        ("Elastic Net", ElasticNetRegularizer(lambda_=0.1, l1_ratio=0.5))
    ]

    print("True coefficients (first 5):", true_coeffs[:5])
    print()

    for name, regularizer in regularizers:
        model = LinearRegression(
            regularizer=regularizer,
            max_iterations=500
        )
        model.fit(X, y)
        model.train(verbose=False)

        print(f"{name:20} - Learned coefficients (first 5): {model._coefficients[:5]}")

    print()


def example_initialization_strategies():
    """Example 6: Different weight initialization strategies."""
    print("=" * 60)
    print("Example 6: Different Weight Initialization Strategies")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(50, 3)
    y = 1 + 2*X[:, 0] - 1*X[:, 1] + 0.5*X[:, 2] + 0.1*np.random.randn(50)

    initializers = [
        ("Zero", ZeroInitializer()),
        ("Xavier", XavierInitializer(seed=42)),
        ("He", HeInitializer(seed=42))
    ]

    for name, initializer in initializers:
        model = LinearRegression(
            initializer=initializer,
            optimizer=AdamOptimizer(learning_rate=0.01),
            max_iterations=200
        )
        model.fit(X, y)
        print(f"{name:10} - Initial coefficients: {model._coefficients}")
        costs = model.train(verbose=False)
        print(f"           - Final cost: {costs[-1]:.6f}, Iterations: {len(costs)}")

    print()


def example_stochastic_gradient_descent():
    """Example 7: Stochastic gradient descent (batch_size=1)."""
    print("=" * 60)
    print("Example 7: Stochastic Gradient Descent")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 2 + 3*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(100)

    # SGD with single sample updates
    model = LinearRegression(
        mode='stochastic',  # This sets batch_size=1 automatically
        optimizer=SGDOptimizer(learning_rate=0.001),
        max_iterations=20  # 20 epochs
    )

    model.fit(X, y)
    costs = model.train(verbose=True)

    print(f"\nFinal coefficients: {model._coefficients}")
    print(f"Final intercept: {model._intercept:.4f}")
    print()


def example_feature_scaling():
    """Example 8: Feature scaling with different scales."""
    print("=" * 60)
    print("Example 8: Feature Scaling")
    print("=" * 60)

    # Generate data with features on very different scales
    np.random.seed(42)
    X = np.random.randn(100, 2)
    X[:, 0] = X[:, 0] * 1        # Feature 1: scale ~1
    X[:, 1] = X[:, 1] * 1000     # Feature 2: scale ~1000
    y = 2 + 3*X[:, 0] + 0.001*X[:, 1] + 0.1*np.random.randn(100)

    print(f"Feature scales - X[:, 0] range: [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}]")
    print(f"               - X[:, 1] range: [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")
    print()

    # Without scaling (will likely fail)
    print("Without scaling:")
    model_no_scale = LinearRegression(max_iterations=100)
    model_no_scale.fit(X, y)
    costs_no_scale = model_no_scale.train(verbose=False)
    print(f"  Converged in {len(costs_no_scale)} iterations, final cost: {costs_no_scale[-1]:.6f}")

    # With StandardScaler
    print("\nWith StandardScaler:")
    model_std = LinearRegression(
        scaler=StandardScaler(),
        max_iterations=100
    )
    model_std.fit(X, y)
    costs_std = model_std.train(verbose=False)
    print(f"  Converged in {len(costs_std)} iterations, final cost: {costs_std[-1]:.6f}")

    # With MinMaxScaler
    print("\nWith MinMaxScaler:")
    model_mm = LinearRegression(
        scaler=MinMaxScaler(feature_range=(0, 1)),
        max_iterations=100
    )
    model_mm.fit(X, y)
    costs_mm = model_mm.train(verbose=False)
    print(f"  Converged in {len(costs_mm)} iterations, final cost: {costs_mm[-1]:.6f}")

    print("\nConclusion: Feature scaling dramatically improves training on poorly scaled data!")
    print()


def example_lr_scheduling():
    """Example 9: Learning rate scheduling."""
    print("=" * 60)
    print("Example 9: Learning Rate Scheduling")
    print("=" * 60)

    # Generate data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 2 + 3*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(100)

    print("Comparing different learning rate schedules:\n")

    # Constant LR (baseline)
    print("1. Constant LR:")
    model_const = LinearRegression(max_iterations=300)
    model_const.fit(X, y)
    costs_const = model_const.train(verbose=False)
    print(f"   Iterations: {len(costs_const)}, Final cost: {costs_const[-1]:.6f}")

    # Time-based decay
    print("\n2. Time-based Decay:")
    model_time = LinearRegression(
        lr_scheduler=TimeBasedDecay(initial_learning_rate=0.1, decay=0.01),
        max_iterations=300
    )
    model_time.fit(X, y)
    costs_time = model_time.train(verbose=False)
    print(f"   Iterations: {len(costs_time)}, Final cost: {costs_time[-1]:.6f}")

    # Step decay
    print("\n3. Step Decay:")
    model_step = LinearRegression(
        lr_scheduler=StepDecay(initial_learning_rate=0.1, step_size=100, drop_rate=0.5),
        max_iterations=300
    )
    model_step.fit(X, y)
    costs_step = model_step.train(verbose=False)
    print(f"   Iterations: {len(costs_step)}, Final cost: {costs_step[-1]:.6f}")

    # Exponential decay
    print("\n4. Exponential Decay:")
    model_exp = LinearRegression(
        lr_scheduler=ExponentialDecay(initial_learning_rate=0.1, decay=0.01),
        max_iterations=300
    )
    model_exp.fit(X, y)
    costs_exp = model_exp.train(verbose=False)
    print(f"   Iterations: {len(costs_exp)}, Final cost: {costs_exp[-1]:.6f}")

    print("\nConclusion: LR scheduling can improve convergence speed and final performance!")
    print()


def example_gradient_clipping():
    """Example 10: Gradient clipping for stability."""
    print("=" * 60)
    print("Example 10: Gradient Clipping")
    print("=" * 60)

    # Generate data with potential for large gradients
    np.random.seed(42)
    X = np.random.randn(80, 2) * 10  # Large scale features
    y = 50 + 30*X[:, 0] + 20*X[:, 1] + np.random.randn(80)

    print("Training on data with large feature scales:\n")

    # Without clipping
    print("Without gradient clipping:")
    model_no_clip = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.001),
        max_iterations=200
    )
    model_no_clip.fit(X, y)
    costs_no_clip = model_no_clip.train(verbose=False)
    print(f"   Iterations: {len(costs_no_clip)}, Final cost: {costs_no_clip[-1]:.6f}")

    # With clipping
    print("\nWith gradient clipping (clip_gradient=5.0):")
    model_clip = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.001),
        clip_gradient=5.0,
        max_iterations=200
    )
    model_clip.fit(X, y)
    costs_clip = model_clip.train(verbose=False)
    print(f"   Iterations: {len(costs_clip)}, Final cost: {costs_clip[-1]:.6f}")

    # Combined: clipping + scaling
    print("\nBest: Gradient clipping + Feature scaling:")
    model_both = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.01),
        scaler=StandardScaler(),
        clip_gradient=5.0,
        max_iterations=200
    )
    model_both.fit(X, y)
    costs_both = model_both.train(verbose=False)
    print(f"   Iterations: {len(costs_both)}, Final cost: {costs_both[-1]:.6f}")

    print("\nConclusion: Gradient clipping prevents instability, but scaling is often better!")
    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Modular Linear Regression - Example Usage")
    print("=" * 60 + "\n")

    # Run examples
    example_basic_usage()
    example_with_adam_optimizer()
    example_mini_batch_training()
    results = example_comparing_optimizers()
    example_regularization_comparison()
    example_initialization_strategies()
    example_stochastic_gradient_descent()
    example_feature_scaling()
    example_lr_scheduling()
    example_gradient_clipping()

    # Optional: Plot optimizer comparison
    try:
        plt.figure(figsize=(10, 6))
        for name, result in results.items():
            plt.plot(result['costs'], label=name)
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.title('Optimizer Comparison')
        plt.legend()
        plt.grid(True)
        plt.yscale('log')
        plt.savefig('optimizer_comparison.png')
        print("📊 Optimizer comparison plot saved as 'optimizer_comparison.png'")
    except Exception as e:
        print(f"Could not save plot: {e}")

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
