import numpy as np
from neuron import Neuron
from log import logger
import matplotlib.pyplot as plt


class NeuralNetwork:
    """
    A simple one hidden layer with 2 neuron Neural Network class.
    """

    def __init__(self):
        self.epoch = 1000

        neuron1 = Neuron()
        neuron2 = Neuron()
        neuron3 = Neuron()

        self.bias_1 = 0.1
        self.bias_2 = 0.1
        self.bias_3 = 0.1

        self.learning_rate = 0.1

        self.neuron1 = neuron1
        self.neuron2 = neuron2
        self.neuron3 = neuron3

        self.n1_w1 = np.random.normal()
        self.n1_w2 = np.random.normal()

        self.n2_w1 = np.random.normal()
        self.n2_w2 = np.random.normal()

        self.n3_w1 = np.random.normal()
        self.n3_w2 = np.random.normal()

        self.output1 = 0.0
        self.output2 = 0.0
        self.output3 = 0.0

    def forward_propagation(self, input: np.ndarray) -> float:
        # Neuron outputs
        self.output1 = self.neuron1.run(
            input, np.array([self.n1_w1, self.n1_w2]), self.bias_1
        )
        self.output2 = self.neuron2.run(
            input, np.array([self.n2_w1, self.n2_w2]), self.bias_2
        )
        self.output3 = self.neuron3.run(
            np.array([self.output1, self.output2]),
            np.array([self.n3_w1, self.n3_w2]),
            self.bias_3,
        )

        # Output neuron
        return self.output3

    def backward_propagation(self, mse: float, input: np.ndarray, val: float) -> None:
        """
        Backward propagation to update weights based on the error.
        :param mse: Mean Squared Error from the output.
        """

        dloss_wrt_output = -2 * (val - self.output3)
        # Calculate gradients for neuron 3
        doutput_wrt_n1 = self.neuron1.sigmoid_derivative(self.output3) * self.n3_w1

        doutput_wrt_n3_w1 = self.neuron1.sigmoid_derivative(self.output3) * self.output1
        doutput_wrt_n3_w2 = self.neuron1.sigmoid_derivative(self.output3) * self.output2
        doutput_wrt_b3 = self.neuron1.sigmoid_derivative(self.output3)

        doutput_wrt_n2 = self.neuron1.sigmoid_derivative(self.output3) * self.n3_w2
        doutput_wrt_n1 = self.neuron1.sigmoid_derivative(self.output3) * self.n3_w1

        # Update weights for neuron 3
        self.n3_w1 -= self.learning_rate * (dloss_wrt_output * doutput_wrt_n3_w1)
        self.n3_w2 -= self.learning_rate * (dloss_wrt_output * doutput_wrt_n3_w2)
        self.bias_3 -= self.learning_rate * (dloss_wrt_output * doutput_wrt_b3)

        # Neuron 1
        dn1_wrt_n1_w1 = self.neuron1.sigmoid_derivative(self.output1) * input[0]
        dn1_wrt_n1_w2 = self.neuron1.sigmoid_derivative(self.output1) * input[1]
        dn1_wrt_b1 = self.neuron1.sigmoid_derivative(self.output1)

        # Update weights for neuron 1
        self.n1_w1 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n1 * dn1_wrt_n1_w1
        )
        self.n1_w2 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n1 * dn1_wrt_n1_w2
        )
        self.bias_1 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n1 * dn1_wrt_b1
        )

        # Neuron 2
        dn2_wrt_n2_w1 = self.neuron1.sigmoid_derivative(self.output2) * input[0]
        dn2_wrt_n2_w2 = self.neuron1.sigmoid_derivative(self.output2) * input[1]
        dn2_wrt_b2 = self.neuron1.sigmoid_derivative(self.output2)

        # Update weights for neuron 2
        self.n2_w1 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n2 * dn2_wrt_n2_w1
        )
        self.n2_w2 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n2 * dn2_wrt_n2_w2
        )
        self.bias_3 -= self.learning_rate * (
            dloss_wrt_output * doutput_wrt_n2 * dn2_wrt_b2
        )

    def train(self, input: np.ndarray, target: np.ndarray) -> list:
        """
        Train the network with a single input and target output.
        :param input: Input data for the network.
        :param target: Target output for the input data.
        :param learning_rate: Learning rate for weight updates.
        """
        m_metrics = []
        for j in range(self.epoch):
            metrics: list = []
            for i, _ in enumerate(input):
                input_data = input[i]
                target_data = target[i]

                # Forward propagation
                preds = self.forward_propagation(input_data)

                # Calculate error
                mse_error = (target_data - preds) ** 2  # MSE loss

                # Backward propagation
                self.backward_propagation(mse_error, input_data, target[i])

                metrics.append(mse_error)
                logger.info(
                    f"Training on input {input_data} with target {target_data}, "
                    f"predicted {preds}, MSE error {mse_error}"
                )
            m_metrics.append([j, np.mean(metrics)])
        return m_metrics


if __name__ == "__main__":
    # Test NeuralNetwork class:
    network = NeuralNetwork()

    # Assert Feedforward
    inputs = np.array([[2, 3], [1, 4]])
    DEFAULT_WEIGHT = 0.5
    network.n1_w1 = 0
    network.n1_w2 = 2
    network.n2_w1 = 0
    network.n2_w2 = 2
    network.n3_w1 = 0
    network.n3_w2 = 2
    network.bias_1 = 3
    network.bias_2 = 3
    network.bias_3 = 3

    output = network.forward_propagation(inputs[0])
    assert (
        output >= 0.9933055082 and output <= 0.9933055083
    ), "Output is not in the expected range."
    logger.info("Feedforward test passed successfully.")

    # Assert Backpropagation
    input = np.array([[-2, -1], [25, 6], [17, 4], [-15, -6]])
    target = np.array([1, 0, 0, 1])
    metrics = network.train(input, target)

    plt.figure(figsize=(10, 6))
    plt.plot([m[0] for m in metrics], [m[1] for m in metrics])
    plt.xlabel("Epoch")
    plt.ylabel("Average MSE Error")
    plt.title("Training MSE Error Over Epochs")
    plt.grid(True)
    plt.show()
