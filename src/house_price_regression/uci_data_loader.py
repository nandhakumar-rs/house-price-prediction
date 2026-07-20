from pathlib import Path

import pandas as pd


COLUMN_NAMES = {
    "No": "id",
    "X1 transaction date": "transaction_date",
    "X2 house age": "house_age",
    "X3 distance to the nearest MRT station": "distance_to_mrt_m",
    "X4 number of convenience stores": "convenience_stores",
    "X5 latitude": "latitude",
    "X6 longitude": "longitude",
    "Y house price of unit area": "house_price_per_unit_area",
}


def load_uci_real_estate_data(file_path: Path) -> pd.DataFrame:
    # Load the original Excel dataset from UCI.
    #
    # We keep this separate from the synthetic CSV loader because the real dataset
    # has more columns and comes in Excel format.
    data = pd.read_excel(file_path)

    # Rename long original column names into shorter project-friendly names.
    #
    # Why rename?
    # Short names make later training code easier to read.
    data = data.rename(columns=COLUMN_NAMES)

    # The id column is only a row number.
    # It is not useful for prediction, so we remove it.
    data = data.drop(columns=["id"])

    return data