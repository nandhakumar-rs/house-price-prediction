import csv
from pathlib import Path


def load_house_data(file_path: Path) -> tuple[list[float], list[float]]:
    """
    Load house areas and prices from a CSV file.

    Returns:
        A tuple containing:
        - A list of house areas
        - A list of house prices
    """

    areas: list[float] = []
    prices: list[float] = []

    with file_path.open(mode="r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            area = float(row["area_sqft"])
            price = float(row["price_inr"])

            areas.append(area)
            prices.append(price)

    return areas, prices