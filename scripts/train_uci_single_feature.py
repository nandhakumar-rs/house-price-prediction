from pathlib import Path

from house_price_regression.training import calculate_gradients
from house_price_regression.training import calculate_training_mse
from house_price_regression.training import update_parameters
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
FEATURE_COLUMN = "convenience_stores"
TARGET_COLUMN = "house_price_per_unit_area"


def main() -> None:
    data = load_uci_real_estate_data(DATA_PATH)

    # We train with one real feature first.
    #
    # Formula: predicted_price = weight * convenience_stores + bias
    #
    # Weight means:
    # - how much house_price_per_unit_area changes when convenience_stores increases by 1
    #
    # Bias means:
    # - the base prediction when convenience_stores is 0
    input_values = data[FEATURE_COLUMN].astype(float).to_list()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    weight = 0.0
    bias = 0.0

    # Learning rate controls the step size for weight and bias updates.
    #
    # This can be larger than the synthetic dataset learning rate because
    # convenience_stores has small values like 0, 1, 2 ... 10.
    learning_rate = 0.01

    # Epoch means one full pass over the dataset.
    epochs = 5000

    print("feature=convenience_stores")
    print("target=house_price_per_unit_area")
    print()
    print("epoch,weight,bias,mean_squared_error")

    for epoch in range(1, epochs + 1):
        weight_gradient, bias_gradient = calculate_gradients(
            input_values,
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

        # Print only selected epochs to see progress without printing 5000 lines.
        if epoch == 1 or epoch % 1000 == 0:
            mse = calculate_training_mse(
                input_values,
                actual_prices,
                weight,
                bias,
            )

            print(
                f"{epoch},"
                f"{weight:.4f},"
                f"{bias:.4f},"
                f"{mse:.4f}"
            )

    print()
    print(f"final_weight={weight:.4f}")
    print(f"final_bias={bias:.4f}")
    print(f"final_mean_squared_error={mse:.4f}")


if __name__ == "__main__":
    main()