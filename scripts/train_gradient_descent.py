from pathlib import Path

from house_price_regression.data_loader import load_house_data
from house_price_regression.training import calculate_gradients
from house_price_regression.training import calculate_training_mse
from house_price_regression.training import update_parameters


DATA_PATH = Path("data/raw/house_prices.csv")


def main() -> None:
    areas, actual_prices = load_house_data(DATA_PATH)

    weight = 0.0
    bias = 0.0

    # Learning rate controls how big each update step should be.
    #
    # If learning rate is too high:
    # - weight and bias may jump too much
    # - MSE may increase instead of decrease
    #
    # If learning rate is too low:
    # - weight and bias will improve very slowly
    #
    # We use a very small value because house prices and square feet values are large.
    learning_rate = 0.0000001

    # Epoch means one full pass over the dataset.
    #
    # If epochs = 5000, the model will look at the full dataset 5000 times.
    # In each epoch, it calculates gradients and updates weight and bias once.
    epochs = 5000

    print("epoch,weight,bias,mean_squared_error")

    for epoch in range(1, epochs + 1):
        # Calculate how weight and bias should change based on current predictions.
        weight_gradient, bias_gradient = calculate_gradients(
            areas,
            actual_prices,
            weight,
            bias,
        )

        # Update weight and bias by taking a small step in the direction
        # that reduces MSE.
        weight, bias = update_parameters(
            weight,
            bias,
            weight_gradient,
            bias_gradient,
            learning_rate,
        )

        # We do not print MSE for every epoch because it would print 5000 lines.
        #
        # epoch == 1:
        # - shows the starting improvement after the first update
        #
        # epoch % 1000 == 0:
        # - shows progress every 1000 epochs
        # - helps us confirm MSE is reducing over time
        if epoch == 1 or epoch % 1000 == 0:
            mse = calculate_training_mse(areas, actual_prices, weight, bias)

            print(
                f"{epoch},"
                f"{weight:.2f},"
                f"{bias:.2f},"
                f"{mse:.0f}"
            )

    print()
    print(f"final_weight={weight:.2f}")
    print(f"final_bias={bias:.2f}")
    print(f"final_mean_squared_error={mse:.0f}")


if __name__ == "__main__":
    main()