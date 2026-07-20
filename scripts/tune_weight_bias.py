from pathlib import Path

from house_price_regression.data_loader import load_house_data
from house_price_regression.metrics import calculate_mean_squared_error
from house_price_regression.model import predict_price


DATA_PATH = Path("data/raw/house_prices.csv")


def main() -> None:
    areas, actual_prices = load_house_data(DATA_PATH)

    # We manually try different weight and bias values.
    #
    # Formula: predicted_price = weight * area + bias
    #
    # Weight controls the slope of the prediction line.
    # - Higher weight means the line becomes steeper.
    # - Lower weight means the line becomes flatter.
    #
    # Bias moves the full prediction line up or down.
    # - Higher bias increases every prediction.
    # - Lower bias decreases every prediction.
    #
    # Changing weight and bias changes the MSE.
    # The best weight and bias are the values that produce the lowest MSE.
    #
    # Later, gradient descent will update these values automatically.

    weight_bias_options = [
        (3400, 0),
        (3500, 0),
        (3600, 0),
        (3500, 50000),
        (3450, 75000),
        (3550, 50500),
        (3550, 51000),
    ]

    best_weight = None
    best_bias = None
    best_mse = None

    print("weight,bias,mean_squared_error")

    for weight, bias in weight_bias_options:
        predicted_prices = []

        for area in areas:
            # Formula: predicted_price = weight * area + bias
            predicted_price = predict_price(area, weight, bias)
            predicted_prices.append(predicted_price)

        # Formula: mse = total squared error / number of samples
        # Why MSE?
        # It gives one score to compare different weight and bias choices.
        mse = calculate_mean_squared_error(actual_prices, predicted_prices)

        print(f"{weight},{bias},{mse:.0f}")

        if best_mse is None or mse < best_mse:
            best_weight = weight
            best_bias = bias
            best_mse = mse

    print()
    print(f"best_weight={best_weight}")
    print(f"best_bias={best_bias}")
    print(f"best_mean_squared_error={best_mse:.0f}")


if __name__ == "__main__":
    main()