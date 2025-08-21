import numpy as np
from log import logger


class Neuron:
    def sigmoid(self, x) -> float:
        """
        Sigmoid activation function.
        Returns: float, the sigmoid of x
        """
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x: float) -> float:
        """
        Derivative of the sigmoid function.
        Returns: float, the derivative of the sigmoid at x
        """
        return x * (1 - x)

    def run(self, input: np.ndarray, weights: np.ndarray, bias: float) -> float:
        """
        inputs: list or tuple of floats, same length as weights
        Returns: float, output after sigmoid activation
        """
        z = np.dot(input, weights) + bias
        return self.sigmoid(z)


if __name__ == "__main__":
    # Example usage
    inputs_args = np.array([2, 3])
    weights_args = np.array([1, 2])
    BIAS = 0.1

    neuron = Neuron()
    output = neuron.run(inputs_args, weights_args, BIAS)

    assert (
        output >= 0.99969 and output <= 0.99970
    ), "Output is not in the expected range."
    logger.info("Neurot test passed successfully.")
