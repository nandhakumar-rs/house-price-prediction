import random


def train_test_split(
    input_values: list[float],
    target_values: list[float],
    test_size: float,
    seed: int,
) -> tuple[list[float], list[float], list[float], list[float]]:
    # Train/test split separates data into:
    # - training data: used to learn weight and bias
    # - test data: used only after training to evaluate the model
    #
    # Why seed?
    # Random split should be repeatable, so we can get the same result each run.
    paired_values = list(zip(input_values, target_values))

    random.seed(seed)
    random.shuffle(paired_values)

    # Formula: test_count = total samples * test_size
    #
    # If we have 414 rows and test_size = 0.2,
    # around 20% of rows will be used for testing.
    test_count = int(len(paired_values) * test_size)

    test_pairs = paired_values[:test_count]
    train_pairs = paired_values[test_count:]

    train_inputs = [input_value for input_value, _ in train_pairs]
    train_targets = [target_value for _, target_value in train_pairs]

    test_inputs = [input_value for input_value, _ in test_pairs]
    test_targets = [target_value for _, target_value in test_pairs]

    return train_inputs, test_inputs, train_targets, test_targets

def train_test_split_features(
    feature_rows: list[list[float]],
    target_values: list[float],
    test_size: float,
    seed: int,
) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    # Each feature row contains multiple input values.
    #
    # Example:
    # [house_age, convenience_stores]
    #
    # We keep the feature row and target together before shuffling,
    # so the input and output do not get mismatched.
    paired_values = list(zip(feature_rows, target_values))

    random.seed(seed)
    random.shuffle(paired_values)

    test_count = int(len(paired_values) * test_size)

    test_pairs = paired_values[:test_count]
    train_pairs = paired_values[test_count:]

    train_features = [features for features, _ in train_pairs]
    train_targets = [target for _, target in train_pairs]

    test_features = [features for features, _ in test_pairs]
    test_targets = [target for _, target in test_pairs]

    return train_features, test_features, train_targets, test_targets