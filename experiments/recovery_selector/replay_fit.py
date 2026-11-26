"""Replay a recovery selector fit from published feature vectors and action returns."""

import argparse
import json
import math
from pathlib import Path


def distribution(weights, features):
    logits = [sum(w * x for w, x in zip(row, features, strict=True)) for row in weights]
    offset = max(logits)
    values = [math.exp(logit - offset) for logit in logits]
    normalizer = sum(values)
    return [value / normalizer for value in values]


def objective(weights, states):
    return sum(
        sum(p * q for p, q in zip(distribution(weights, features), returns, strict=True))
        for features, returns in states
    ) / len(states)


def reproduce(record):
    names = [action['name'] for _, action in sorted(record['actions'].items(),
                                                      key=lambda item: int(item[0]))]
    observations = record.get('states')
    if observations is None:
        observations = [{'features': record['feature_vector'], 'Q': record['Q']}]
    states = [(state['features'], [state['Q'][name] for name in names]) for state in observations]
    weights = [row.copy() for row in record['weights_before']]
    initial = objective(weights, states)

    for _ in range(record['optimizer_steps']):
        gradient = [[0.0 for _ in row] for row in weights]
        for features, returns in states:
            probabilities = distribution(weights, features)
            expected = sum(p * q for p, q in zip(probabilities, returns, strict=True))
            for index, (probability, value) in enumerate(zip(probabilities, returns, strict=True)):
                slope = probability * (value - expected)
                for column, feature in enumerate(features):
                    gradient[index][column] += slope * feature
        scale = record['learning_rate'] / len(states)
        for row, derivatives in zip(weights, gradient, strict=True):
            for column, derivative in enumerate(derivatives):
                row[column] += scale * derivative

    final = objective(weights, states)
    error = max(abs(actual - expected)
                for actual_row, expected_row in zip(weights, record['weights_after'], strict=True)
                for actual, expected in zip(actual_row, expected_row, strict=True))
    if (error > 1e-12
            or not math.isclose(initial, record['J_before'], rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(final, record['J_after'], rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError('The recorded weights or objective could not be reproduced')
    return {'training_states': len(states), 'steps': record['optimizer_steps'],
            'initial_objective': initial, 'final_objective': final, 'max_weight_error': error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path, help='Published selector weights JSON')
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding='utf-8'))
    print(json.dumps(reproduce(record), indent=2))


if __name__ == '__main__':
    main()
