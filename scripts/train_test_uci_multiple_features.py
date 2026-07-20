from pathlib import Path

from house_price_regression.data_split import train_test_split_features
from house_price_regression.training_multiple import calculate_multiple_gradients
from house_price_regression.training_multiple import calculate_multiple_training_mse
from house_price_regression.training_multiple import update_multiple_parameters
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
FEATURE_COLUMNS = ["house_age", "convenience_stores"]
TARGET_COLUMN = "house_price_per_unit_area"


def main() -> None:
    data = load_uci_real_estate_data(DATA_PATH)

    feature_rows = data[FEATURE_COLUMNS].astype(float).values.tolist()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    train_features, test_features, train_prices, test_prices = train_test_split_features(
        feature_rows,
        actual_prices,
        test_size=0.2,
        seed=42,
    )

    weights = [0.0, 0.0]
    bias = 0.0

    learning_rate = 0.001
    epochs = 20000

    print(f"features={','.join(FEATURE_COLUMNS)}")
    print(f"target={TARGET_COLUMN}")
    print(f"train_rows={len(train_features)}")
    print(f"test_rows={len(test_features)}")
    print()
    print("epoch,house_age_weight,convenience_stores_weight,bias,train_mse")

    for epoch in range(1, epochs + 1):
        weight_gradients, bias_gradient = calculate_multiple_gradients(
            train_features,
            train_prices,
            weights,
            bias,
        )

        weights, bias = update_multiple_parameters(
            weights,
            bias,
            weight_gradients,
            bias_gradient,
            learning_rate,
        )

        if epoch == 1 or epoch % 1000 == 0:
            train_mse = calculate_multiple_training_mse(
                train_features,
                train_prices,
                weights,
                bias,
            )

            print(
                f"{epoch},"
                f"{weights[0]:.4f},"
                f"{weights[1]:.4f},"
                f"{bias:.4f},"
                f"{train_mse:.4f}"
            )

    test_mse = calculate_multiple_training_mse(
        test_features,
        test_prices,
        weights,
        bias,
    )

    print()
    print(f"final_house_age_weight={weights[0]:.4f}")
    print(f"final_convenience_stores_weight={weights[1]:.4f}")
    print(f"final_bias={bias:.4f}")
    print(f"final_train_mse={train_mse:.4f}")
    print(f"final_test_mse={test_mse:.4f}")


if __name__ == "__main__":
    main()