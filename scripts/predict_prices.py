from pathlib import Path

from house_price_regression.data_loader import load_house_data
from house_price_regression.model import predict_price


DATA_PATH = Path("data/raw/house_prices.csv")


def main() -> None:
    areas, prices = load_house_data(DATA_PATH)

    weight = 3500
    bias = 0

    print("area_sqft,actual_price,predicted_price")

    for area, actual_price in zip(areas, prices):
        predicted_price = predict_price(area, weight, bias)

        print(f"{area:.0f},{actual_price:.0f},{predicted_price:.0f}")


if __name__ == "__main__":
    main()