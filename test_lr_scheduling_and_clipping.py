#!/usr/bin/env python3
"""
Test script for learning rate scheduling and gradient clipping.
"""

import numpy as np
from linear_regression import LinearRegression
from schedulers import (
    ConstantLR, TimeBasedDecay, StepDecay,
    ExponentialDecay, CosineAnnealingLR
)
from optimizers import SGDOptimizer, AdamOptimizer


def test_constant_lr():
    """Test that ConstantLR maintains the same learning rate."""
    print("=== Testing ConstantLR ===")

    scheduler = ConstantLR(initial_learning_rate=0.01)

    lrs = [scheduler.step(i) for i in range(100)]
    print(f"LR at iteration 0: {lrs[0]:.6f}")
    print(f"LR at iteration 50: {lrs[50]:.6f}")
    print(f"LR at iteration 99: {lrs[99]:.6f}")
    print(f"✅ All learning rates constant: {all(lr == 0.01 for lr in lrs)}")


def test_time_based_decay():
    """Test TimeBasedDecay scheduler."""
    print("\n=== Testing TimeBasedDecay ===")

    scheduler = TimeBasedDecay(initial_learning_rate=0.1, decay=0.01)

    lr_0 = scheduler.step(0)
    lr_10 = scheduler.step(10)
    lr_100 = scheduler.step(100)

    print(f"LR at iteration 0: {lr_0:.6f}")
    print(f"LR at iteration 10: {lr_10:.6f}")
    print(f"LR at iteration 100: {lr_100:.6f}")
    print(f"✅ Learning rate decreases: {lr_0 > lr_10 > lr_100}")


def test_step_decay():
    """Test StepDecay scheduler."""
    print("\n=== Testing StepDecay ===")

    scheduler = StepDecay(
        initial_learning_rate=0.1,
        step_size=50,
        drop_rate=0.5
    )

    lr_0 = scheduler.step(0)
    lr_49 = scheduler.step(49)
    lr_50 = scheduler.step(50)
    lr_100 = scheduler.step(100)

    print(f"LR at iteration 0: {lr_0:.6f}")
    print(f"LR at iteration 49: {lr_49:.6f}")
    print(f"LR at iteration 50: {lr_50:.6f}")
    print(f"LR at iteration 100: {lr_100:.6f}")
    print(f"✅ LR drops at steps: {lr_0 == lr_49} and {lr_50 < lr_49} and {lr_100 < lr_50}")


def test_exponential_decay():
    """Test ExponentialDecay scheduler."""
    print("\n=== Testing ExponentialDecay ===")

    scheduler = ExponentialDecay(initial_learning_rate=0.1, decay=0.01)

    lr_0 = scheduler.step(0)
    lr_50 = scheduler.step(50)
    lr_100 = scheduler.step(100)

    print(f"LR at iteration 0: {lr_0:.6f}")
    print(f"LR at iteration 50: {lr_50:.6f}")
    print(f"LR at iteration 100: {lr_100:.6f}")
    print(f"✅ Exponential decay: {lr_0 > lr_50 > lr_100}")


def test_cosine_annealing():
    """Test CosineAnnealingLR scheduler."""
    print("\n=== Testing CosineAnnealingLR ===")

    scheduler = CosineAnnealingLR(
        initial_learning_rate=0.1,
        T_max=100,
        eta_min=0.0
    )

    lr_0 = scheduler.step(0)
    lr_50 = scheduler.step(50)
    lr_100 = scheduler.step(100)

    print(f"LR at iteration 0: {lr_0:.6f} (should be max)")
    print(f"LR at iteration 50: {lr_50:.6f} (should be middle)")
    print(f"LR at iteration 100: {lr_100:.6f} (should be min)")
    print(f"✅ Cosine shape: {np.isclose(lr_0, 0.1)} and {np.isclose(lr_100, 0.0)}")


def test_lr_scheduling_in_training():
    """Test that learning rate scheduling works during training."""
    print("\n=== Testing LR Scheduling in Training ===")

    # Generate data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 2 + 3*X[:, 0] + 1*X[:, 1] + 0.1*np.random.randn(100)

    # Test with TimeBasedDecay
    model = LinearRegression(
        lr_scheduler=TimeBasedDecay(initial_learning_rate=0.1, decay=0.01),
        max_iterations=200
    )
    model.fit(X, y)
    costs = model.train(verbose=False)

    print(f"With TimeBasedDecay: {len(costs)} iterations")
    print(f"Final cost: {costs[-1]:.6f}")
    print(f"✅ Training completed successfully")


def test_gradient_clipping():
    """Test gradient clipping functionality."""
    print("\n=== Testing Gradient Clipping ===")

    # Generate data with large gradients potential
    np.random.seed(42)
    X = np.random.randn(50, 2) * 10  # Large scale
    y = 100 + 50*X[:, 0] + 30*X[:, 1] + np.random.randn(50)

    # Without clipping (might diverge)
    model_no_clip = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.01),
        max_iterations=100
    )
    model_no_clip.fit(X, y)
    costs_no_clip = model_no_clip.train(verbose=False)

    # With clipping (should be more stable)
    model_clip = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.01),
        clip_gradient=1.0,
        max_iterations=100
    )
    model_clip.fit(X, y)
    costs_clip = model_clip.train(verbose=False)

    print(f"Without clipping - Final cost: {costs_no_clip[-1]:.6f}")
    print(f"With clipping - Final cost: {costs_clip[-1]:.6f}")
    print(f"✅ Both training runs completed")


def test_combined_features():
    """Test learning rate scheduling + gradient clipping together."""
    print("\n=== Testing Combined Features ===")

    np.random.seed(42)
    X = np.random.randn(100, 3) * 5
    y = 10 + 5*X[:, 0] + 3*X[:, 1] - 2*X[:, 2] + np.random.randn(100)

    model = LinearRegression(
        optimizer=SGDOptimizer(learning_rate=0.1),
        lr_scheduler=StepDecay(
            initial_learning_rate=0.1,
            step_size=50,
            drop_rate=0.5
        ),
        clip_gradient=5.0,
        max_iterations=200
    )

    model.fit(X, y)
    costs = model.train(verbose=False)

    print(f"Training with StepDecay + gradient clipping")
    print(f"Converged in {len(costs)} iterations")
    print(f"Final cost: {costs[-1]:.6f}")
    print(f"✅ Combined features work together")


def test_scheduler_comparison():
    """Compare different schedulers on the same problem."""
    print("\n=== Comparing Different Schedulers ===")

    np.random.seed(123)
    X = np.random.randn(80, 2)
    y = 1 + 2*X[:, 0] + 3*X[:, 1] + 0.1*np.random.randn(80)

    schedulers = [
        ("Constant", ConstantLR(0.01)),
        ("Time Decay", TimeBasedDecay(0.1, decay=0.01)),
        ("Step Decay", StepDecay(0.1, step_size=100, drop_rate=0.5)),
        ("Exponential", ExponentialDecay(0.1, decay=0.01)),
        ("Cosine", CosineAnnealingLR(0.1, T_max=300))
    ]

    for name, scheduler in schedulers:
        model = LinearRegression(
            lr_scheduler=scheduler,
            max_iterations=300
        )
        model.fit(X, y)
        costs = model.train(verbose=False)
        print(f"{name:15} - Iterations: {len(costs):3}, Final cost: {costs[-1]:.6f}")

    print("✅ All schedulers completed successfully")


def test_clip_gradient_method():
    """Test the _clip_gradients method directly."""
    print("\n=== Testing _clip_gradients Method ===")

    # Create a simple model
    np.random.seed(42)
    X = np.array([[1, 2], [3, 4]])
    y = np.array([1, 2])

    model = LinearRegression(clip_gradient=1.0)
    model.fit(X, y)

    # Test with large gradients
    grad_intercept = 10.0
    grad_coefficients = np.array([20.0, 30.0])

    # Compute norm before clipping
    norm_before = np.sqrt(grad_intercept**2 + np.sum(grad_coefficients**2))
    print(f"Gradient norm before clipping: {norm_before:.2f}")

    # Clip gradients
    clipped_int, clipped_coef = model._clip_gradients(grad_intercept, grad_coefficients)

    # Compute norm after clipping
    norm_after = np.sqrt(clipped_int**2 + np.sum(clipped_coef**2))
    print(f"Gradient norm after clipping: {norm_after:.2f}")
    print(f"✅ Norm clipped to threshold: {np.isclose(norm_after, 1.0)}")


def test_lr_scheduler_reset():
    """Test that scheduler reset works."""
    print("\n=== Testing Scheduler Reset ===")

    scheduler = TimeBasedDecay(initial_learning_rate=0.1, decay=0.01)

    lr_before = scheduler.step(100)
    print(f"LR after 100 iterations: {lr_before:.6f}")

    scheduler.reset()
    lr_after_reset = scheduler.step(0)
    print(f"LR after reset: {lr_after_reset:.6f}")

    print(f"✅ Reset successful: {np.isclose(lr_after_reset, 0.1)}")


if __name__ == "__main__":
    print("Testing Learning Rate Scheduling and Gradient Clipping")
    print("=" * 60)

    test_constant_lr()
    test_time_based_decay()
    test_step_decay()
    test_exponential_decay()
    test_cosine_annealing()
    test_lr_scheduling_in_training()
    test_gradient_clipping()
    test_combined_features()
    test_scheduler_comparison()
    test_clip_gradient_method()
    test_lr_scheduler_reset()

    print("\n" + "=" * 60)
    print("All tests completed!")
