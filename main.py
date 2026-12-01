
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from rbf_network import RBFNetwork


SEED = 42
BASE_DIR = Path(__file__).resolve().parent

N = 4
K = 64
M = 2

P_TRAIN = 500
P_TEST = 150


LEARNING_RATE = 0.05
EPOCHS = 5000
WIDTH_SCALE = 1.5



def prepare_data():
    """
    Generate synthetic training and testing
    datasets for a nonlinear regression task.

    Input dimension:  N = 4
    Output dimension: M = 2

    Training patterns: 500
    Testing patterns:  150
    """

    rng = np.random.default_rng(SEED)

    # Generate independent input patterns
    X_train = rng.uniform(
        0.0, 1.0, size=(P_TRAIN, N)
    )

    X_test = rng.uniform(
        0.0, 1.0, size=(P_TEST, N)
    )

    # Generate corresponding teacher values
    Y_train = target_function(X_train)
    Y_test = target_function(X_test)

    # Combine inputs and teacher values
    train_data = np.column_stack(
        (X_train, Y_train)
    )

    test_data = np.column_stack(
        (X_test, Y_test)
    )

    # Save training dataset
    np.savetxt(
        BASE_DIR / "training_data.txt",
        train_data,
        fmt="%.10f",
        header=f"P={P_TRAIN} N={N} M={M}"
    )

    # Save testing dataset
    np.savetxt(
        BASE_DIR / "test_data.txt",
        test_data,
        fmt="%.10f",
        header=f"P={P_TEST} N={N} M={M}"
    )

    print("Synthetic datasets generated.")
    print("Training patterns:", P_TRAIN)
    print("Testing patterns:", P_TEST)


def load_data(filename):
    """Read inputs and teacher values."""

    data = np.loadtxt(
        BASE_DIR / filename,
        comments="#",
        ndmin=2
    )

    X = data[:, :N]
    Y_teacher = data[:, N:N + M]

    return X, Y_teacher



def plot_learning_curve(history):

    plt.figure(figsize=(10, 5))

    plt.semilogy(
        history[:, 0],
        np.maximum(history[:, 1], 1e-16),
        label="Training loss"
    )

    if history.shape[1] == 3:

        plt.semilogy(
            history[:, 0],
            np.maximum(history[:, 2], 1e-16),
            label="Testing loss"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Half Squared Error")
    plt.title(
        "RBF Network - Learning Curve"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "learning_curve.png",
        dpi=300
    )

    plt.show()


def print_predictions(network, X, Y_teacher):
    """Compare predictions against teacher values."""

    Y_pred = network.predict(X)

    for p in range(min(10, len(X))):

        print(f"\nPattern {p + 1}")
        print("Input:      ", X[p])
        print("Teacher:    ", Y_teacher[p])
        print("Prediction: ", np.round(Y_pred[p], 6))
        print(
            "Error:      ",
            np.round(Y_teacher[p] - Y_pred[p], 6)
        )


# Generates teacher values
def target_function(X):
    """
    Known nonlinear mapping used to generate
    synthetic teacher values.
    """

    y1 = (
        np.sin(np.pi * X[:, 0]) +
        X[:, 1] ** 2
    )

    y2 = (
        np.cos(np.pi * X[:, 2]) -
        X[:, 3]
    )

    return np.column_stack((y1, y2))


if __name__ == "__main__":
    print("PA-C: RADIAL BASIS FUNCTION NETWORK")
    print("=" * 54)

    # ---------------------------------
    # 1. Data preparation
    # ---------------------------------

    prepare_data()

    X_train, Y_train = load_data(
        "training_data.txt"
    )

    X_test, Y_test = load_data(
        "test_data.txt"
    )

    print("\nDataset information")
    print("Training inputs: ", X_train.shape)
    print("Training targets:", Y_train.shape)
    print("Testing inputs:  ", X_test.shape)
    print("Testing targets: ", Y_test.shape)

    # ---------------------------------
    # 2. Initialize the network
    # ---------------------------------

    network = RBFNetwork(
        N=N,
        K=K,
        M=M,
        learning_rate=LEARNING_RATE,
        seed=SEED
    )

    network.initialize_rbf_layer(X_train, width_scale=WIDTH_SCALE)

    print(f"\nNetwork architecture: {N}-{K}-{M}")

    print("\nRBF layer information")

    print("Center matrix shape:", network.C.shape)
    print("Width vector shape:", network.s.shape)
    print("Weight matrix shape:", network.W.shape)

    print("Minimum width:", np.min(network.s))
    print("Maximum width:", np.max(network.s))
    print("Average width:", np.mean(network.s))
    # ---------------------------------
    # 3. Train using gradient descent
    # ---------------------------------

    print("\nTraining network...\n")

    start = perf_counter()

    history = network.train(
        X_train,
        Y_train,
        epochs=EPOCHS,
        X_test=X_test,
        Y_test=Y_test
    )

    training_time = perf_counter() - start

    # ---------------------------------
    # 4. Evaluate the network
    # ---------------------------------

    train_metrics = network.evaluate(
        X_train, Y_train
    )

    test_metrics = network.evaluate(
        X_test, Y_test
    )

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)

    for name, value in train_metrics.items():
        print(f"{name.upper():10s}: {value:.10f}")

    print(f"Training time: {training_time:.6f}s")

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    for name, value in test_metrics.items():
        print(f"{name.upper():10s}: {value:.10f}")

    print_predictions(
        network, X_test, Y_test
    )

    # ---------------------------------
    # 5. Export learning results
    # ---------------------------------

    network.save_learning_curve(
        BASE_DIR / "learning_curve.txt"
    )

    plot_learning_curve(history)