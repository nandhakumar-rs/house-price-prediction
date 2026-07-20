from pathlib import Path

from house_price_regression.data_loader import load_house_data


def calculate_mean(values: list[float]) -> float:
    """Calculate the arithmetic mean of a list of numbers."""

    if not values:
        raise ValueError("Cannot calculate the mean of an empty list.")

    return sum(values) / len(values)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "raw" / "house_prices.csv"

    areas, prices = load_house_data(dataset_path)

    print("House Price Dataset")
    print("-------------------")
    print(f"Number of samples: {len(areas)}")
    print(f"Feature: area_sqft")
    print(f"Target: price_inr")
    print()

    print("First five samples:")

    for index in range(min(5, len(areas))):
        print(
            f"Sample {index + 1}: "
            f"area={areas[index]:.0f} sqft, "
            f"price=₹{prices[index]:,.0f}"
        )

    print()
    print(f"Minimum area: {min(areas):,.0f} sqft")
    print(f"Maximum area: {max(areas):,.0f} sqft")
    print(f"Average area: {calculate_mean(areas):,.0f} sqft")
    print(f"Minimum price: ₹{min(prices):,.0f}")
    print(f"Maximum price: ₹{max(prices):,.0f}")
    print(f"Average price: ₹{calculate_mean(prices):,.0f}")


if __name__ == "__main__":
    main()