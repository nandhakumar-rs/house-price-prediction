from pathlib import Path

from house_price_regression.uci_data_loader import load_uci_real_estate_data


DATA_PATH = Path("data/raw/real_estate_valuation.xlsx")
TARGET_COLUMN = "house_price_per_unit_area"


def main() -> None:
    data = load_uci_real_estate_data(DATA_PATH)

    print("dataset=uci_real_estate_valuation")
    print(f"rows={len(data)}")
    print(f"columns={len(data.columns)}")
    print()

    print("column_names")
    for column_name in data.columns:
        print(f"- {column_name}")

    print()
    print("missing_values")
    for column_name, missing_count in data.isna().sum().items():
        print(f"{column_name}={missing_count}")

    print()
    print("target_summary")
    print(f"min={data[TARGET_COLUMN].min():.2f}")
    print(f"max={data[TARGET_COLUMN].max():.2f}")
    print(f"mean={data[TARGET_COLUMN].mean():.2f}")

    print()
    print("first_5_rows")
    print(data.head().to_string(index=False))


if __name__ == "__main__":
    main()