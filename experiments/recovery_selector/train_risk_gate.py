"""Fit a small early-risk classifier using development trajectories only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FEATURES = ['roll_deg', 'pitch_deg', 'angular_speed_rad_s', 'root_z',
            'incumbent_score', 'incumbent_tilt_deg',
            'roll_rate', 'pitch_rate', 'angular_accel', 'height_rate']
SCALES = np.asarray([45., 60., 5., .3, 20., 90., 100., 100., 10., .3])


def features(row, previous):
    values = [row[key] for key in FEATURES[:6]]
    dt = row['t'] - previous['t']
    values.extend((row[key] - previous[key]) / dt if dt > 0 else 0.
                  for key in ('roll_deg', 'pitch_deg', 'angular_speed_rad_s', 'root_z'))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    samples, sources = [], {}
    for seed in (106100, 106104, 106107, 106114):
        path = args.replay / str(seed) / 'n9_nominal/report.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        sources[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        fall_time = report['start_time'] + report['row']['seconds']
        history = report['incumbent_window']
        for index, row in enumerate(history):
            remaining = fall_time - row['t']
            if report['row']['fell'] and 2.0 < remaining < 3.0:
                continue
            samples.append({'seed': seed, 'time': row['t'],
                            'features': features(row, history[max(0, index - 3)]),
                            'label': int(report['row']['fell'] and remaining <= 2.0)})
    x = np.asarray([sample['features'] for sample in samples]) / SCALES
    y = np.asarray([sample['label'] for sample in samples], dtype=float)
    weights = np.where(y > 0, .5 / y.sum(), .5 / (1 - y).sum())
    rng = np.random.default_rng(20261126)
    w1 = rng.normal(0, .25, (len(FEATURES), 16))
    b1 = np.zeros(16)
    w2 = rng.normal(0, .25, 16)
    b2 = 0.
    learning_rate, regularization, steps = .15, .001, 2000
    log = []
    for step in range(steps):
        hidden = np.tanh(x @ w1 + b1)
        logits = hidden @ w2 + b2
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        loss = float(np.sum(weights * (np.logaddexp(0, logits) - y * logits)))
        dz = weights * (probabilities - y)
        dh = dz[:, None] * w2 * (1 - hidden ** 2)
        grad_w1 = x.T @ dh + regularization * w1
        grad_w2 = hidden.T @ dz + regularization * w2
        w1 -= learning_rate * grad_w1
        b1 -= learning_rate * dh.sum(axis=0)
        w2 -= learning_rate * grad_w2
        b2 -= learning_rate * dz.sum()
        if step % 50 == 0 or step == steps - 1:
            log.append({'step': step + 1, 'weighted_cross_entropy': loss})
    probabilities = 1 / (1 + np.exp(-np.clip(np.tanh(x @ w1 + b1) @ w2 + b2, -40, 40)))
    healthy = np.asarray([s['seed'] in (106100, 106107) for s in samples])
    threshold = min(.995, max(.5, float(probabilities[healthy].max()) + .02))
    for sample, probability in zip(samples, probabilities, strict=True):
        sample['probability'] = float(probability)
    result = {'schema': 'early_risk_gate_v2', 'features': FEATURES, 'history_lag': 3, 'scales': SCALES.tolist(),
              'w1': w1.tolist(), 'b1': b1.tolist(), 'w2': w2.tolist(), 'b2': float(b2),
              'threshold': threshold, 'optimizer_steps': steps, 'learning_rate': learning_rate,
              'regularization': regularization, 'training_seeds': [106100, 106104, 106107, 106114],
              'target': 'nominal fall within 2 seconds; omit 2-3 second ambiguous window',
              'source_sha256': sources, 'training_samples': samples, 'loss_log': log,
              'healthy_false_positives': int(np.sum(probabilities[healthy] >= threshold)),
              'positive_recall': float(np.mean(probabilities[y > 0] >= threshold))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({key: result[key] for key in ('threshold', 'optimizer_steps',
                      'healthy_false_positives', 'positive_recall')}, indent=2))
    for seed in (106100, 106104, 106107, 106114):
        matches = [s for s in samples if s['seed'] == seed and s['probability'] >= threshold]
        print(seed, 'first_trigger', matches[:1])


if __name__ == '__main__':
    main()
