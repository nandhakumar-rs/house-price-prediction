def predict_price(area_sqft: float, weight: float, bias: float) -> float:
    """
    Predict house price using a simple linear regression formula.

    Formula:
        predicted_price = weight * area_sqft + bias
    """

    return weight * area_sqft + bias