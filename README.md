# PA-C — Radial Basis Function Network

Technical Neural Networks (MA-INF 4204) — WS 2026/27

## 1. Objective

For this assignment, We implemented a Radial Basis Function (RBF) network in Python to approximate a nonlinear mapping from a four-dimensional input space to a two-dimensional output space. We used an input-data-driven approach to determine the centers and widths of the RBF neurons and cumulative gradient descent to adjust the output weights.

## 2. Methodology

### Training and test data

We initially used the data from PA-A. Since the dataset consisted of only 11 patterns, we then decided to generate our own data to better demonstrate the functionality of the network. The input values were sampled uniformly from the interval [0, 1], and the corresponding teacher values were calculated using the following functions:

$$\hat{y}_1 = \sin(\pi x_1) + x_2^2$$

$$\hat{y}_2 = \cos(\pi x_3) - x_4$$

A total of 500 training patterns and 150 separate test patterns were generated. Each pattern consists of four input values and two teacher values. The data were saved to `training_data.txt` and `test_data.txt` and then read back into the program. A random seed of 42 was used for reproducibility.

### Network architecture and initialization

We opted for a 4–64–2 RBF network with the following configuration:

| Parameter | Value |
|---|---:|
| Input neurons (N) | 4 |
| RBF neurons (K) | 64 |
| Output neurons (M) | 2 |
| Learning rate | 0.05 |
| Number of epochs | 5,000 |
| Width scale | 1.5 |
| Random seed | 42 |

**Centers:** We chose the input-data-driven method described in Lecture 6. The centers were determined by randomly selecting 64 distinct input patterns from the training dataset. No teacher values or test patterns were used to determine the centers.

**Widths:** For each center, we calculated the Euclidean distance to its nearest neighboring center. The width was then obtained by multiplying this distance by a factor of 1.5:

$$s_k = 1.5\min_{j\ne k}\|C_k-C_j\|_2$$

The factor was chosen to allow some overlap between neighboring Gaussian functions. The centers and widths were kept fixed throughout training.

**Weights:** The weights between the RBF layer and the output layer were initialized randomly from the interval [-0.5, 0.5]. The weight matrix has dimensions 64 × 2. No output bias was used.

### Forward propagation

For a given input pattern, the Euclidean distance between the input vector and each center is calculated. The response of RBF neuron $k$ is then obtained using the Gaussian transfer function:

$$z_k(X) = \exp\left(-\frac{\|X-C_k\|_2^2}{2s_k^2}\right)$$

The output neurons calculate a weighted sum of the RBF responses:

$$y_m = \sum_{k=1}^{K}w_{km}z_k(X)$$

In the implementation, the RBF responses of all patterns are stored in a matrix $R$, which allows the network output to be calculated as $Y=RW$.

### Weight adjustment using gradient descent

We chose cumulative gradient descent, whereby the weights are updated after considering all training patterns. The error function used in the implementation is the half squared error averaged over the number of patterns:

$$F = \frac{1}{2P}\sum_{p=1}^{P}\sum_{m=1}^{M}(\hat{y}_m^p-y_m^p)^2$$

From this error function, the weight adjustment rule is given by:

$$\Delta w_{km}=\frac{\eta}{P}\sum_{p=1}^{P}(\hat{y}_m^p-y_m^p)z_k(X^p)$$

In matrix form, the update is implemented as:

$$W \leftarrow W+\frac{\eta}{P}R^T(\hat{Y}-Y)$$

Since the centers and widths do not change during training, the RBF response matrix only needs to be calculated once before the training loop. The same learning rate is used for both output neurons. The training and test losses are recorded at each epoch, but only the training data are used for weight updates.

## 3. Results and discussion

After 5,000 epochs, the following results were obtained:

| Metric | Training | Testing |
|---|---:|---:|
| Initial loss | 2.643653 | 2.635476 |
| Final loss | 0.014005 | 0.019192 |
| MSE | 0.014005 | 0.019192 |
| RMSE | 0.118343 | 0.138536 |
| MAE | 0.089202 | 0.101769 |

The training run took approximately 1.61 seconds on my machine, including the monitoring of the test loss.

The training loss decreased considerably during the first 500 epochs and continued to decrease more gradually throughout the remaining epochs. A similar trend was observed for the test loss. The learning curve is saved in `learning_curve.txt` and visualized in the figure below.

![Training and testing learning curves](learning_curve.png)

Since the number of training patterns is greater than the number of RBF neurons (P = 500, K = 64), the network operates in the approximation regime. Unlike my initial experiment with the small PA-A dataset, the network was able to approximate the teacher values reasonably well on unseen data. The test error was slightly higher than the training error, which is expected.

For example, for one of the test patterns the teacher values were approximately (0.6735, -1.6399), while the network predicted (0.6314, -1.7207). The test MAE of 0.1018 indicates that the absolute difference between the teacher and predicted values was about 0.10 units on average across both outputs.

From the learning curve, there was no observed increase in test loss at the reported epochs. This suggests that the network generalizes reasonably well for the generated data. However, the training and test patterns were sampled from the same input distribution, and only one network configuration and random seed were considered. We therefore cannot conclude that the selected number of centers or widths is optimal. A separate validation dataset would be necessary if these parameters were to be tuned systematically.