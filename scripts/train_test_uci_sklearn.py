from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from house_price_regression.data_split import train_test_split_features
from house_price_regression.scaler import fit_standard_scaler
from house_price_regression.scaler import transform_features
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")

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
    data = load_uci_real_estate_data(DATA_PATH)

    feature_rows = data[FEATURE_COLUMNS].astype(float).values.tolist()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    train_features, test_features, train_prices, test_prices = train_test_split_features(
        feature_rows,
        actual_prices,
        test_size=0.2,
        seed=42,
    )

    # Same as v10, scaling values are calculated only from train data.
    # This avoids test data leakage.
    means, standard_deviations = fit_standard_scaler(train_features)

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

    # LinearRegression is scikit-learn's linear regression model.
    #
    # It learns the same things we learned manually:
    # - weights for each feature
    # - bias/intercept
    #
    # But instead of slowly updating weights using gradient descent,
    # scikit-learn calculates the best values directly.
    model = LinearRegression()

    # fit() means train the model.
    #
    # Inputs:
    # - scaled_train_features -> x values
    # - train_prices -> actual y values
    #
    # After this line, the model has learned:
    # - model.coef_ -> weights
    # - model.intercept_ -> bias
    model.fit(scaled_train_features, train_prices)

    # predict() uses the learned weights and bias to calculate predictions.
    train_predictions = model.predict(scaled_train_features)
    test_predictions = model.predict(scaled_test_features)

    # mean_squared_error() is the scikit-learn version of our MSE calculation.
    train_mse = mean_squared_error(train_prices, train_predictions)
    test_mse = mean_squared_error(test_prices, test_predictions)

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

    for feature_name, weight in zip(FEATURE_COLUMNS, model.coef_):
        print(f"{feature_name}_weight={weight:.4f}")

    print(f"bias={model.intercept_:.4f}")
    print(f"train_mse={train_mse:.4f}")
    print(f"test_mse={test_mse:.4f}")


if __name__ == "__main__":
    main()