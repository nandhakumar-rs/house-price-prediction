from pathlib import Path

from house_price_regression.data_loader import load_house_data
from house_price_regression.metrics import calculate_error
from house_price_regression.metrics import calculate_mean_squared_error
from house_price_regression.metrics import calculate_squared_error
from house_price_regression.model import predict_price


DATA_PATH = Path("data/raw/house_prices.csv")


def main() -> None:
    areas, actual_prices = load_house_data(DATA_PATH)

    weight = 3500
    bias = 0

    predicted_prices = []

    print("area_sqft,actual_price,predicted_price,error,squared_error")

    for area, actual_price in zip(areas, actual_prices):
        # Formula: predicted_price = weight * area + bias
        predicted_price = predict_price(area, weight, bias)

        # Formula: error = actual price - predicted price
        error = calculate_error(actual_price, predicted_price)

        # Formula: squared_error = error²
        # Why square?
        # It removes negative signs and punishes large mistakes more.
        squared_error = calculate_squared_error(actual_price, predicted_price)

        predicted_prices.append(predicted_price)

        print(
            f"{area:.0f},"
            f"{actual_price:.0f},"
            f"{predicted_price:.0f},"
            f"{error:.0f},"
            f"{squared_error:.0f}"
        )

    # Formula: mse = total squared error / number of samples
    # Why mean?
    # It gives one average error score for the full dataset.
    mse = calculate_mean_squared_error(actual_prices, predicted_prices)

    print()
    print(f"mean_squared_error={mse:.0f}")


if __name__ == "__main__":
    main()