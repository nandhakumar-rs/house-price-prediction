import math
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from house_price_regression.data_split import train_test_split_features
from house_price_regression.scaler import fit_standard_scaler
from house_price_regression.scaler import transform_features
from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
TARGET_COLUMN = "house_price_per_unit_area"

FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "house_age_squared",
    "distance_to_mrt_m",
    "log_distance_to_mrt_m",
    "convenience_stores",
    "latitude",
    "longitude",
]


class HouseFeatures(BaseModel):
    transaction_date: float
    house_age: float
    distance_to_mrt_m: float
    convenience_stores: float
    latitude: float
    longitude: float


class TrainedModel:
    def __init__(self) -> None:
        self.model = LinearRegression()
        self.means: list[float] = []
        self.standard_deviations: list[float] = []
        self.train_mse = 0.0
        self.test_mse = 0.0

    def train(self) -> None:
        data = load_uci_real_estate_data(DATA_PATH)

        # Feature engineering.
        #
        # house_age_squared helps the model learn curved age effect.
        # log_distance_to_mrt_m helps the model learn non-linear distance effect.
        data["house_age_squared"] = data["house_age"].astype(float) ** 2
        data["log_distance_to_mrt_m"] = data["distance_to_mrt_m"].astype(float).map(
            lambda distance: math.log(distance + 1)
        )

        feature_rows = data[FEATURE_COLUMNS].astype(float).values.tolist()
        actual_prices = data[TARGET_COLUMN].astype(float).to_list()

        train_features, test_features, train_prices, test_prices = train_test_split_features(
            feature_rows,
            actual_prices,
            test_size=0.2,
            seed=42,
        )

        # Scaling values are calculated only from training data.
        self.means, self.standard_deviations = fit_standard_scaler(train_features)

        scaled_train_features = transform_features(
            train_features,
            self.means,
            self.standard_deviations,
        )

        scaled_test_features = transform_features(
            test_features,
            self.means,
            self.standard_deviations,
        )

        self.model.fit(scaled_train_features, train_prices)

        train_predictions = self.model.predict(scaled_train_features)
        test_predictions = self.model.predict(scaled_test_features)

        self.train_mse = mean_squared_error(train_prices, train_predictions)
        self.test_mse = mean_squared_error(test_prices, test_predictions)

    def predict(self, house_features: HouseFeatures) -> float:
        house_age_squared = house_features.house_age ** 2
        log_distance_to_mrt_m = math.log(house_features.distance_to_mrt_m + 1)

        feature_row = [
            [
                house_features.transaction_date,
                house_features.house_age,
                house_age_squared,
                house_features.distance_to_mrt_m,
                log_distance_to_mrt_m,
                house_features.convenience_stores,
                house_features.latitude,
                house_features.longitude,
            ]
        ]

        # Scale user input using the same training mean and std.
        scaled_feature_row = transform_features(
            feature_row,
            self.means,
            self.standard_deviations,
        )

        prediction = self.model.predict(scaled_feature_row)[0]

        return float(prediction)


trained_model = TrainedModel()
trained_model.train()

app = FastAPI(title="House Price Regression API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    return {
        "model": "distance_log_plus_house_age_squared",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "weights": {
            feature_name: round(float(weight), 4)
            for feature_name, weight in zip(FEATURE_COLUMNS, trained_model.model.coef_)
        },
        "bias": round(float(trained_model.model.intercept_), 4),
        "train_mse": round(float(trained_model.train_mse), 4),
        "test_mse": round(float(trained_model.test_mse), 4),
    }


@app.post("/predict")
def predict_price(house_features: HouseFeatures) -> dict[str, float]:
    predicted_price = trained_model.predict(house_features)

    return {
        "predicted_house_price_per_unit_area": round(predicted_price, 4)
    }