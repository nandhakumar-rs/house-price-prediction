# House Price Regression From Scratch

A version-by-version machine learning experiment for understanding the
fundamental concepts behind regression.

## Goal

Build linear regression from scratch and use it to predict house prices.

The early versions focus on mathematics and Python implementation.
Later versions will apply the same concepts to a real-world dataset and
compare the implementation with standard machine learning libraries.

## Dataset progression

1. Synthetic house-price dataset
2. UCI Real Estate Valuation dataset

## Version progress

### v0 — Dataset Setup and Exploration

- Created a small synthetic house-price dataset.
- Defined house area as the input feature.
- Defined house price as the prediction target.
- Created a reusable CSV data loader.
- Added a script to inspect samples and basic statistics.

## Run v0

```bash
PYTHONPATH=src uv run python scripts/inspect_dataset.py