from house_price_regression.metrics import calculate_mean_squared_error
from house_price_regression.model import predict_price
from house_price_regression.model import predict_linear

def calculate_gradients(
    areas: list[float],
    actual_prices: list[float],
    weight: float,
    bias: float,
) -> tuple[float, float]:
    weight_gradient = 0
    bias_gradient = 0

    number_of_samples = len(areas)

    for input_value, actual_price in zip(areas, actual_prices):
        # Formula: predicted_price = weight * area + bias
        predicted_price = predict_linear(input_value, weight, bias)
        
        # Formula: prediction_error = predicted value - actual value
        #
        # Why predicted - actual here?
        # Gradient descent needs direction.
        # If prediction is too high, this value is positive.
        # If prediction is too low, this value is negative.
        prediction_error = predicted_price - actual_price

        # Formula: weight_gradient = 2 * error * input
        #
        # Weight controls the slope of the line.
        # This gradient tells how the slope should change to reduce MSE.

        # Formula: weight_gradient = error * input
        #
        # This comes from differentiating:
        # cost = (1 / 2n) * sum(error²)
        #
        # The 2 from error² cancels with 1/2.
        weight_gradient += 2 * prediction_error * input_value

        # Formula: bias_gradient = 2 * error
        #
        # Bias moves the full line up or down.
        # This gradient tells how the line should shift to reduce MSE.

        # Formula: bias_gradient = error
        #
        # This also comes from differentiating:
        # cost = (1 / 2n) * sum(error²)
        bias_gradient += 2 * prediction_error

    # Formula: average_gradient = total_gradient / number of samples
    #
    # Why mean?
    # We want one average update direction for the whole dataset.

    
    weight_gradient = weight_gradient / number_of_samples
    bias_gradient = bias_gradient / number_of_samples

    return weight_gradient, bias_gradient


def update_parameters(
    weight: float,
    bias: float,
    weight_gradient: float,
    bias_gradient: float,
    learning_rate: float,
) -> tuple[float, float]:
    # Formula: new_weight = weight - learning_rate * weight_gradient
    # Formula: new_bias = bias - learning_rate * bias_gradient
    #
    # Why subtract?
    # The gradient points toward increasing error.
    # So we move in the opposite direction to reduce MSE.
    new_weight = weight - learning_rate * weight_gradient
    new_bias = bias - learning_rate * bias_gradient

    return new_weight, new_bias


def train_linear_regression(
    areas: list[float],
    actual_prices: list[float],
    learning_rate: float,
    epochs: int,
) -> tuple[float, float]:
    weight = 0.0
    bias = 0.0

    for _ in range(epochs):
        weight_gradient, bias_gradient = calculate_gradients(
            areas,
            actual_prices,
            weight,
            bias,
        )

        weight, bias = update_parameters(
            weight,
            bias,
            weight_gradient,
            bias_gradient,
            learning_rate,
        )

    return weight, bias


def calculate_predictions(
    areas: list[float],
    weight: float,
    bias: float,
) -> list[float]:
    predicted_prices = []

    for area in areas:
        predicted_price = predict_price(area, weight, bias)
        predicted_prices.append(predicted_price)

    return predicted_prices


def calculate_training_mse(
    areas: list[float],
    actual_prices: list[float],
    weight: float,
    bias: float,
) -> float:
    predicted_prices = calculate_predictions(areas, weight, bias)
    return calculate_mean_squared_error(actual_prices, predicted_prices)