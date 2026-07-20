from house_price_regression.metrics import calculate_mean_squared_error
from house_price_regression.model import predict_multiple


def calculate_multiple_gradients(
    feature_rows: list[list[float]],
    actual_values: list[float],
    weights: list[float],
    bias: float,
) -> tuple[list[float], float]:
    weight_gradients = [0.0 for _ in weights]
    bias_gradient = 0.0

    number_of_samples = len(feature_rows)

    for input_values, actual_value in zip(feature_rows, actual_values):
        # Formula: predicted = w1*x1 + w2*x2 + bias
        predicted_value = predict_multiple(input_values, weights, bias)

        # Formula: error = predicted value - actual value
        prediction_error = predicted_value - actual_value

        for index, input_value in enumerate(input_values):
            # Formula: weight_gradient = error * input_value
            #
            # This comes from differentiating:
            # cost = (1 / 2n) * sum(error²)
            weight_gradients[index] += prediction_error * input_value

        # Formula: bias_gradient = error
        bias_gradient += prediction_error

    # Formula: average gradient = total gradient / number of samples
    weight_gradients = [
        gradient / number_of_samples for gradient in weight_gradients
    ]
    bias_gradient = bias_gradient / number_of_samples

    return weight_gradients, bias_gradient


def update_multiple_parameters(
    weights: list[float],
    bias: float,
    weight_gradients: list[float],
    bias_gradient: float,
    learning_rate: float,
) -> tuple[list[float], float]:
    new_weights = []

    for weight, gradient in zip(weights, weight_gradients):
        # Formula: new_weight = weight - learning_rate * weight_gradient
        new_weight = weight - learning_rate * gradient
        new_weights.append(new_weight)

    # Formula: new_bias = bias - learning_rate * bias_gradient
    new_bias = bias - learning_rate * bias_gradient

    return new_weights, new_bias


def calculate_multiple_training_mse(
    feature_rows: list[list[float]],
    actual_values: list[float],
    weights: list[float],
    bias: float,
) -> float:
    predictions = [
        predict_multiple(input_values, weights, bias)
        for input_values in feature_rows
    ]

    return calculate_mean_squared_error(actual_values, predictions)