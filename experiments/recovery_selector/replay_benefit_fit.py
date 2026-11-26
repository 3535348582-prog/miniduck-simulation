"""Reproduce the published action-benefit fit from its paired trajectory returns."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    record = json.loads(args.model.read_text(encoding='utf-8'))
    centers = np.asarray([row['features'] for row in record['samples']])
    returns = np.asarray([row['benefit'] for row in record['samples']])
    distances = np.sum((centers[:, None] - centers[None, :]) ** 2, axis=2)
    bandwidth = float(np.sqrt(np.median(distances[np.triu_indices(len(centers), 1)])))
    kernel = np.exp(-distances / (2 * bandwidth ** 2))
    weights = np.linalg.solve(kernel + record['ridge'] * np.eye(len(centers)), returns)
    error = float(np.max(np.abs(weights - record['coefficients'])))
    if error > 1e-10 or abs(bandwidth - record['bandwidth']) > 1e-12:
        raise ValueError('Published fit could not be reproduced')
    print(json.dumps({'training_pairs': len(centers), 'max_coefficient_error': error,
                      'train_rmse': float(np.sqrt(np.mean((kernel @ weights - returns) ** 2)))}, indent=2))


if __name__ == '__main__':
    main()
