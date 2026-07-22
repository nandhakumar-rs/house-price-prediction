def calculate_mean(values: list[float]) -> float:
    return sum(values) / len(values)


def calculate_standard_deviation(values: list[float], mean: float) -> float:
    # Formula: std = sqrt(average squared distance from mean)
    squared_distances = [(value - mean) ** 2 for value in values]
    variance = sum(squared_distances) / len(values)

    return variance ** 0.5

# Common scaling methods include dividing by the maximum value,
# min-max/mean normalization, and standardization.
# We use standardization: (value - mean) / standard_deviation.
# It centers each feature around 0 and gives it a similar typical range,
# helping gradient descent update different feature weights evenly.
def fit_standard_scaler(
    feature_rows: list[list[float]],
) -> tuple[list[float], list[float]]:
    # We calculate mean and standard deviation for each feature column.
    #
    # Why?
    # Each feature has a different range, so each feature needs its own scaling values.
    feature_count = len(feature_rows[0])

    means = []
    standard_deviations = []

    for feature_index in range(feature_count):
        column_values = [row[feature_index] for row in feature_rows]

        mean = calculate_mean(column_values)
        standard_deviation = calculate_standard_deviation(column_values, mean)

        means.append(mean)
        standard_deviations.append(standard_deviation)

    return means, standard_deviations


def transform_features(
    feature_rows: list[list[float]],
    means: list[float],
    standard_deviations: list[float],
) -> list[list[float]]:
    scaled_rows = []

    for row in feature_rows:
        scaled_row = []

        for value, mean, standard_deviation in zip(row, means, standard_deviations):
            # Formula: scaled_value = (value - mean) / standard_deviation
            #
            # Why subtract mean?
            # It centers the feature around 0.
            #
            # Why divide by standard deviation?
            # It makes the feature scale more consistent.
            scaled_value = (value - mean) / standard_deviation
            scaled_row.append(scaled_value)

        scaled_rows.append(scaled_row)

    return scaled_rows