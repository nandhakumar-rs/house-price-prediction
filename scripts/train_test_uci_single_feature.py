from pathlib import Path

from house_price_regression.data_split import train_test_split
from house_price_regression.metrics import calculate_mean_squared_error
from house_price_regression.model import predict_linear
from house_price_regression.training import calculate_gradients
from house_price_regression.training import update_parameters
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
FEATURE_COLUMN = "convenience_stores"
TARGET_COLUMN = "house_price_per_unit_area"


def main() -> None:
    data = load_uci_real_estate_data(DATA_PATH)

    input_values = data[FEATURE_COLUMN].astype(float).to_list()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    train_inputs, test_inputs, train_prices, test_prices = train_test_split(
        input_values,
        actual_prices,
        test_size=0.2,
        seed=42,
    )

    weight = 0.0
    bias = 0.0
    learning_rate = 0.01
    epochs = 5000

    print("feature=convenience_stores")
    print("target=house_price_per_unit_area")
    print(f"train_rows={len(train_inputs)}")
    print(f"test_rows={len(test_inputs)}")
    print()
    print("epoch,weight,bias,train_mse")

    for epoch in range(1, epochs + 1):
        # Gradients are calculated only from training data.
        #
        # Why?
        # The test data should stay unseen during training.
        weight_gradient, bias_gradient = calculate_gradients(
            train_inputs,
            train_prices,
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

        if epoch == 1 or epoch % 1000 == 0:
            train_predictions = [
                predict_linear(input_value, weight, bias)
                for input_value in train_inputs
            ]

            # Formula: train_mse = average squared error on training data
            train_mse = calculate_mean_squared_error(
                train_prices,
                train_predictions,
            )

            print(f"{epoch},{weight:.4f},{bias:.4f},{train_mse:.4f}")

    test_predictions = [
        predict_linear(input_value, weight, bias)
        for input_value in test_inputs
    ]

    # Formula: test_mse = average squared error on unseen test data
    #
    # Why test MSE?
    # It checks how the trained model performs on data it did not learn from.
    test_mse = calculate_mean_squared_error(test_prices, test_predictions)

    print()
    print(f"final_weight={weight:.4f}")
    print(f"final_bias={bias:.4f}")
    print(f"final_train_mse={train_mse:.4f}")
    print(f"final_test_mse={test_mse:.4f}")


if __name__ == "__main__":
    main()