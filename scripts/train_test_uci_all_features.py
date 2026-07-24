from pathlib import Path

from house_price_regression.data_split import train_test_split_features
from house_price_regression.scaler import fit_standard_scaler
from house_price_regression.scaler import transform_features
from house_price_regression.training_multiple import calculate_multiple_gradients
from house_price_regression.training_multiple import calculate_multiple_training_mse
from house_price_regression.training_multiple import update_multiple_parameters
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")


# Each feature will get its own weight.
# Formula:
# predicted_price =
#     transaction_date_weight * transaction_date
#   + house_age_weight * house_age
#   + distance_to_mrt_m_weight * distance_to_mrt_m
#   + convenience_stores_weight * convenience_stores
#   + latitude_weight * latitude
#   + longitude_weight * longitude
#   + bias
FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]

TARGET_COLUMN = "house_price_per_unit_area"


def main() -> None:
    # Load the cleaned UCI real estate dataset.
    data = load_uci_real_estate_data(DATA_PATH)

    # Convert selected feature columns and target column into plain Python lists.
    #
    # feature_rows example:
    # [
    #   [transaction_date, house_age, distance_to_mrt_m, convenience_stores, latitude, longitude],
    #   ...
    # ]
    #
    # actual_prices example:
    # [
    #   house_price_per_unit_area,
    #   ...
    # ]
    feature_rows = data[FEATURE_COLUMNS].astype(float).values.tolist()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    # Split data into train and test sets.
    #
    # Train data is used to learn weights and bias.
    # Test data is used only after training to check how well the model works
    # on unseen data.
    train_features, test_features, train_prices, test_prices = train_test_split_features(
        feature_rows,
        actual_prices,
        test_size=0.2,
        seed=42,
    )

    # Feature scaling is calculated only using training data.
    #
    # Why not use full dataset?
    # If we calculate mean and standard deviation using full dataset,
    # information from test data will leak into the training process.
    #
    # Formula:
    # scaled_value = (value - mean) / standard_deviation
    means, standard_deviations = fit_standard_scaler(train_features)

    # Apply the training mean and standard deviation to both train and test data.
    #
    # This keeps train and test values on the same scale.
    scaled_train_features = transform_features(
        train_features,
        means,
        standard_deviations,
    )

    scaled_test_features = transform_features(
        test_features,
        means,
        standard_deviations,
    )

    # Start with one weight for each feature.
    #
    # Initially all weights and bias are 0.
    # Gradient descent will update these values step by step.
    weights = [0.0 for _ in FEATURE_COLUMNS]
    bias = 0.0

    # Since features are scaled, we can use a bigger learning rate.
    #
    # Epochs means how many times the full training dataset is used
    # to update weights and bias.
    learning_rate = 0.01
    epochs = 5000

    print(f"features={','.join(FEATURE_COLUMNS)}")
    print(f"target={TARGET_COLUMN}")
    print(f"train_rows={len(train_features)}")
    print(f"test_rows={len(test_features)}")
    print()

    print("scaling_values")

    for feature_name, mean, standard_deviation in zip(
        FEATURE_COLUMNS,
        means,
        standard_deviations,
    ):
        print(f"{feature_name}_mean={mean:.4f}")
        print(f"{feature_name}_std={standard_deviation:.4f}")

    print()

    weight_column_names = [
        f"{feature_column}_weight"
        for feature_column in FEATURE_COLUMNS
    ]

    print(
        "epoch,"
        f"{','.join(weight_column_names)},"
        "bias,"
        "train_mse"
    )

    for epoch in range(1, epochs + 1):
        # Calculate how much each weight and bias contributed to the error.
        #
        # Each feature has a separate gradient because each feature has
        # a separate weight.
        weight_gradients, bias_gradient = calculate_multiple_gradients(
            scaled_train_features,
            train_prices,
            weights,
            bias,
        )

        # Update weights and bias in the opposite direction of the gradient.
        #
        # Formula:
        # new_weight = old_weight - learning_rate * weight_gradient
        # new_bias = old_bias - learning_rate * bias_gradient
        weights, bias = update_multiple_parameters(
            weights,
            bias,
            weight_gradients,
            bias_gradient,
            learning_rate,
        )

        # Printing every epoch will create too much output.
        #
        # So we print:
        # - first epoch to see the starting movement
        # - every 1000 epochs to see training progress
        if epoch == 1 or epoch % 1000 == 0:
            train_mse = calculate_multiple_training_mse(
                scaled_train_features,
                train_prices,
                weights,
                bias,
            )

            weight_values = [
                f"{weight:.4f}"
                for weight in weights
            ]

            print(
                f"{epoch},"
                f"{','.join(weight_values)},"
                f"{bias:.4f},"
                f"{train_mse:.4f}"
            )

    # Test MSE is calculated only after training is complete.
    #
    # This tells how well the final model performs on unseen test data.
    test_mse = calculate_multiple_training_mse(
        scaled_test_features,
        test_prices,
        weights,
        bias,
    )

    print()

    for feature_name, weight in zip(FEATURE_COLUMNS, weights):
        print(f"final_{feature_name}_weight={weight:.4f}")

    print(f"final_bias={bias:.4f}")
    print(f"final_train_mse={train_mse:.4f}")
    print(f"final_test_mse={test_mse:.4f}")


if __name__ == "__main__":
    main()