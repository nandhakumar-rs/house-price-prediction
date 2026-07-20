def calculate_error(actual: float, predicted: float) -> float:
    # Formula: error = actual value - predicted value
    return actual - predicted


def calculate_squared_error(actual: float, predicted: float) -> float:
    # Formula: squared_error = error²
    #
    # Why square?
    # 1. It removes negative signs, so positive and negative errors do not cancel each other.
    # 2. It punishes large mistakes more than small mistakes.
    error = calculate_error(actual, predicted)
    return error ** 2


def calculate_mean_squared_error(
    actual_values: list[float],
    predicted_values: list[float],
) -> float:
    total_squared_error = 0

    for actual, predicted in zip(actual_values, predicted_values):
        total_squared_error += calculate_squared_error(actual, predicted)

    # Formula: mse = total squared error / number of samples
    #
    # Why take mean?
    # We need one average error score for the whole dataset.
    # This makes it easier to compare two models or two weight/bias choices.
    return total_squared_error / len(actual_values)