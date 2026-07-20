# def predict_price(area_sqft: float, weight: float, bias: float) -> float:
#     """
#     Predict house price using a simple linear regression formula.

#     Formula:
#         predicted_price = weight * area_sqft + bias
#     """

#     return weight * area_sqft + bias

def predict_linear(input_value: float, weight: float, bias: float) -> float:
    # Formula: predicted_value = weight * input_value + bias
    #
    # Weight controls how much the prediction changes when input increases by 1.
    # Bias shifts the full prediction line up or down.
    return weight * input_value + bias


def predict_price(area_sqft: float, weight: float, bias: float) -> float:
    # Kept for the synthetic house-price scripts.
    # Internally, it uses the same generic linear prediction formula.
    return predict_linear(area_sqft, weight, bias)

def predict_multiple(
    input_values: list[float],
    weights: list[float],
    bias: float,
) -> float:
    # Formula: predicted_value = w1*x1 + w2*x2 + ... + bias
    #
    # Each input feature has its own weight.
    # Example:
    # - house_age has one weight
    # - convenience_stores has another weight
    #
    # Bias shifts the full prediction up or down.
    prediction = bias

    for input_value, weight in zip(input_values, weights):
        prediction += input_value * weight

    return prediction