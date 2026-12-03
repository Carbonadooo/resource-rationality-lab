"""Helpers for the sequential VAT notebook."""

import random
from itertools import product, combinations
from math import factorial, log2


def generate_vat(variables: int, experiments: int, seed: int):
    """Generate distinct experiments containing every input exactly once."""
    if variables < 2 or experiments < 0:
        raise ValueError(
            "Need at least 2 variables and a nonnegative experiment count."
        )

    inputs = list(product([0, 1], repeat=variables))

    if experiments > factorial(len(inputs)):
        raise ValueError(
            "More experiments requested than unique orderings exist."
        )

    print(f"Generating VAT with {variables} variables and {experiments} experiments.")
    print(f"Total possible unique observations: {2 ** variables}")
    print(f"Total possible orderings: {factorial(2 ** variables)}")

    rng = random.Random(seed)
    results = []
    seen = set()

    while len(results) < experiments:
        experiment = tuple(rng.sample(inputs, k=len(inputs)))

        if experiment not in seen:
            seen.add(experiment)
            results.append(experiment)

    return results


def circuit_output(inputs, pair, logical_operation):
    """Predict the circuit's output for a particular hidden pair."""
    first, second = pair
    return int(logical_operation(inputs[first], inputs[second]))


def initial_beliefs(variables):
    """Give every possible hidden pair equal probability."""
    pairs = list(combinations(range(variables), 2))
    return {pair: 1 / len(pairs) for pair in pairs}


def update_beliefs(beliefs, inputs, output, logical_operation):
    """Eliminate inconsistent pairs and renormalize the survivors."""
    weights = {
        pair: probability
        if circuit_output(inputs, pair, logical_operation) == output
        else 0.0
        for pair, probability in beliefs.items()
    }

    total = sum(weights.values())

    if total == 0:
        raise ValueError(
            "Observation contradicts every remaining hypothesis."
        )

    return {
        pair: weight / total
        for pair, weight in weights.items()
    }


def entropy(beliefs):
    """Uncertainty over hidden pairs, measured in bits."""
    return -sum(
        probability * log2(probability)
        for probability in beliefs.values()
        if probability > 0
    )


def expected_information_gain(beliefs, inputs, logical_operation):
    """Expected entropy reduction from observing one specified input."""
    expected_entropy_after = 0.0

    for possible_output in (0, 1):
        output_probability = sum(
            probability
            for pair, probability in beliefs.items()
            if circuit_output(inputs, pair, logical_operation) == possible_output
        )

        if output_probability == 0:
            continue

        hypothetical_beliefs = update_beliefs(
            beliefs, inputs, possible_output, logical_operation
        )

        expected_entropy_after += (
            output_probability * entropy(hypothetical_beliefs)
        )

    return entropy(beliefs) - expected_entropy_after


def expected_next_information_gain(beliefs, remaining_inputs, logical_operation):
    """Average information gain when the next input is uniformly random."""
    if not remaining_inputs:
        return 0.0

    return sum(
        expected_information_gain(beliefs, inputs, logical_operation)
        for inputs in remaining_inputs
    ) / len(remaining_inputs)


def analyze_experiment(experiment, true_pair, logical_operation):
    """Record beliefs and information gain throughout an experiment."""
    variables = len(experiment[0])
    beliefs = initial_beliefs(variables)

    if true_pair not in beliefs:
        raise ValueError(
            "true_pair must be an ascending pair of valid indices."
        )

    records = []

    for step in range(len(experiment) + 1):
        # Only the remaining set matters, not its hidden ordering.
        remaining_inputs = experiment[step:]

        records.append({
            "observations_seen": step,
            "beliefs": beliefs.copy(),
            "confidence": max(beliefs.values()),
            "entropy_bits": entropy(beliefs),
            "expected_next_gain_bits": expected_next_information_gain(
                beliefs, remaining_inputs, logical_operation
            ),
        })

        if not remaining_inputs:
            break

        inputs = experiment[step]
        output = circuit_output(inputs, true_pair, logical_operation)
        beliefs = update_beliefs(beliefs, inputs, output, logical_operation)

    return records


def continuation_utility(eig, utility_per_bit, observation_cost):
    """Value the expected entropy reduction and subtract the observation cost."""
    return utility_per_bit * eig - observation_cost
