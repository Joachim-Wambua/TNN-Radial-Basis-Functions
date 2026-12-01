
import numpy as np


class RBFNetwork:
    """
    N-K-M Radial Basis Function Network.

    N: Number of input neurons.
    K: Number of RBF neurons.
    M: Number of output neurons.

    Center placement: Input-data-driven.
    Width estimation: Nearest-neighbor heuristic.
    Learning: Cumulative gradient descent.
    """

    def __init__(
        self,
        N: int,
        K: int,
        M: int,
        learning_rate: float = 0.1,
        seed: int = 42
    ):
        self.N = N
        self.K = K
        self.M = M

        self.learning_rate = learning_rate
        self.rng = np.random.default_rng(seed)

        self.C = np.zeros((K, N))
        self.s = np.ones(K)

        self.W = self.initialize_weights()
        self.history = []

    def initialize_weights(self):
        """
        Initialize output weights uniformly
        in the interval [-0.5, 0.5].
        """
        return self.rng.uniform(
            -0.5, 0.5, size=(self.K, self.M)
        )

    def set_centers(self, X):
        """
        Input-data-driven center placement.

        Select K distinct patterns from
        the available training data.
        """
        unique_X = np.unique(X, axis=0)

        if self.K > len(unique_X):
            raise ValueError(
                "K exceeds the number of unique patterns."
            )

        indices = self.rng.choice(
            len(unique_X),
            size=self.K,
            replace=False
        )

        self.C = unique_X[indices].copy()

    def set_widths(self, X, scale=0.5):
        """
        Determine each Gaussian width using
        the distance to its nearest center.

        s_k = scale * min(||C_k - C_j||)
        """

        if scale <= 0:
            raise ValueError("Width scale must be positive.")

        if self.K == 1:
            distances = np.linalg.norm(
                X - self.C[0], axis=1
            )

            self.s[0] = max(
                scale * np.mean(distances), 1e-8
            )
            return

        # Pairwise center distances
        differences = (
            self.C[:, None, :] -
            self.C[None, :, :]
        )

        distances = np.linalg.norm(
            differences, axis=2
        )

        # Exclude distance from a center to itself
        np.fill_diagonal(distances, np.inf)

        nearest_distances = np.min(
            distances, axis=1
        )

        self.s = np.maximum(
            scale * nearest_distances, 1e-8
        )

    def initialize_rbf_layer(self, X, width_scale=0.5):
        """Configure centers and widths."""
        self.set_centers(X)
        self.set_widths(X, scale=width_scale)

    def gaussian(self, distance_squared, width):
        """Gaussian radial transfer function."""

        return np.exp(
            -distance_squared / (2 * width ** 2)
        )

    def compute_activations(self, X):
        """
        Calculate the RBF response matrix R.

        X: (P, N)
        C: (K, N)
        R: (P, K)
        """

        X = np.atleast_2d(X)

        if X.shape[1] != self.N:
            raise ValueError("Invalid input dimension.")

        # Difference between every input
        # and every RBF center
        differences = (
            X[:, None, :] -
            self.C[None, :, :]
        )

        # Squared Euclidean distances
        distances_squared = np.sum(
            differences ** 2, axis=2
        )

        # Gaussian activation
        R = self.gaussian(
            distances_squared,
            self.s[None, :]
        )

        return R

    def forward(self, X):
        """
        Forward propagation.

        Y = R W
        """
        R = self.compute_activations(X)

        return R @ self.W

    @staticmethod
    def compute_loss(Y_teacher, Y_pred):
        """
        Half squared error averaged over patterns.
        """

        P = len(Y_teacher)

        return (
            0.5 * np.sum(
                (Y_teacher - Y_pred) ** 2
            ) / P
        )


    def train(
        self,
        X,
        Y_teacher,
        epochs=5000,
        verbose=True,
        X_test=None,
        Y_test=None
    ):
        """
        Cumulative gradient descent with optional
        monitoring of testing loss.
        """

        P = len(X)

        R = self.compute_activations(X)

        monitor_test = (
            X_test is not None
            and Y_test is not None
        )

        if monitor_test:
            R_test = self.compute_activations(X_test)

        self.history = []

        for epoch in range(epochs + 1):

            # Forward propagation
            Y_pred = R @ self.W

            # Prediction error
            error = Y_teacher - Y_pred

            # Training loss
            train_loss = self.compute_loss(
                Y_teacher,
                Y_pred
            )

            if monitor_test:

                test_pred = R_test @ self.W

                test_loss = self.compute_loss(
                    Y_test,
                    test_pred
                )

                self.history.append([
                    epoch,
                    train_loss,
                    test_loss
                ])

            else:
                self.history.append([
                    epoch,
                    train_loss
                ])

            if verbose and epoch % 500 == 0:

                message = (
                    f"Epoch {epoch:5d} | "
                    f"Train loss: {train_loss:.8e}"
                )

                if monitor_test:
                    message += (
                        f" | Test loss: {test_loss:.8e}"
                    )

                print(message)

            if epoch == epochs:
                break

            # Cumulative gradient descent
            delta_W = (
                self.learning_rate / P
            ) * (R.T @ error)

            self.W += delta_W

        return np.array(self.history)


    def predict(self, X):
        """Predict outputs for unseen inputs."""

        return self.forward(X)

    def evaluate(self, X, Y_teacher):
        """Evaluate network performance."""

        Y_pred = self.predict(X)

        error = Y_teacher - Y_pred

        return {
            "loss": self.compute_loss(
                Y_teacher, Y_pred
            ),
            "mse": np.mean(error ** 2),
            "rmse": np.sqrt(np.mean(error ** 2)),
            "mae": np.mean(np.abs(error))
        }

    def save_learning_curve(
        self,
        filename="learning_curve.txt"
    ):

        history = np.array(self.history)

        if history.shape[1] == 3:
            header = "Epoch Train_Loss Test_Loss"
        else:
            header = "Epoch Train_Loss"

        np.savetxt(
            filename,
            history,
            header=header,
            fmt=["%d"] + ["%.12e"] * (
                history.shape[1] - 1
            )
        )