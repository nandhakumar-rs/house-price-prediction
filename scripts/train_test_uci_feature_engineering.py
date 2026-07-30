import math
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from house_price_regression.data_split import train_test_split_features
from house_price_regression.scaler import fit_standard_scaler
from house_price_regression.scaler import transform_features
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
TARGET_COLUMN = "house_price_per_unit_area"

BASE_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]

LOG_DISTANCE_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]

DISTANCE_AND_LOG_DISTANCE_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_to_mrt_m",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]

AGE_ENGINEERED_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "house_age_squared",
    "distance_to_mrt_m",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]

STORES_ENGINEERED_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_to_mrt_m",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "log_convenience_stores",
    "latitude",
    "longitude",
]

ALL_ENGINEERED_FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "house_age_squared",
    "distance_to_mrt_m",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "log_convenience_stores",
    "latitude",
    "longitude",
]


def train_and_evaluate_model(data, feature_columns: list[str], experiment_name: str) -> None:
    feature_rows = data[feature_columns].astype(float).values.tolist()
    actual_prices = data[TARGET_COLUMN].astype(float).to_list()

    train_features, test_features, train_prices, test_prices = train_test_split_features(
        feature_rows,
        actual_prices,
        test_size=0.2,
        seed=42,
    )

    # Calculate scaling values only from training data.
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

    model = LinearRegression()
    model.fit(scaled_train_features, train_prices)

    train_predictions = model.predict(scaled_train_features)
    test_predictions = model.predict(scaled_test_features)

    train_mse = mean_squared_error(train_prices, train_predictions)
    test_mse = mean_squared_error(test_prices, test_predictions)

    print(f"experiment={experiment_name}")
    print(f"features={','.join(feature_columns)}")
    print(f"train_mse={train_mse:.4f}")
    print(f"test_mse={test_mse:.4f}")

    for feature_name, weight in zip(feature_columns, model.coef_):
        print(f"{feature_name}_weight={weight:.4f}")

    print(f"bias={model.intercept_:.4f}")
    print()


def main() -> None:
    data = load_uci_real_estate_data(DATA_PATH)

    # Feature engineering:
    # Convert raw MRT distance into log distance.
    #
    # Why?
    # 100m to 500m may affect price strongly.
    # 5000m to 5400m may not affect price as strongly.
    #
    # log(distance + 1) helps linear regression model this curved relationship.
    data["log_distance_to_mrt_m"] = data["distance_to_mrt_m"].astype(float).map(
        lambda distance: math.log(distance + 1)
    )

    data["log_convenience_stores"] = data["convenience_stores"].astype(float).map(
    lambda stores: math.log(stores + 1)
)

    data["house_age_squared"] = data["house_age"].astype(float) ** 2

    train_and_evaluate_model(
        data,
        BASE_FEATURE_COLUMNS,
        "baseline_all_features",
    )

    train_and_evaluate_model(
        data,
        LOG_DISTANCE_FEATURE_COLUMNS,
        "replace_distance_with_log_distance",
    )

    train_and_evaluate_model(
        data,
        DISTANCE_AND_LOG_DISTANCE_FEATURE_COLUMNS,
        "distance_and_log_distance",
    )

    train_and_evaluate_model(
        data,
        AGE_ENGINEERED_FEATURE_COLUMNS,
        "distance_log_plus_house_age_squared",
    )

    train_and_evaluate_model(
        data,
        STORES_ENGINEERED_FEATURE_COLUMNS,
        "distance_log_plus_log_convenience_stores",
    )

    train_and_evaluate_model(
        data,
        ALL_ENGINEERED_FEATURE_COLUMNS,
        "all_engineered_features",
    )


if __name__ == "__main__":
    main()