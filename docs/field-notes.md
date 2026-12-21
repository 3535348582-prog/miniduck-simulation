# MiniDuck | What made a step count?

I led policy training and evaluation for our 10-joint biped. My teammates and I assembled, calibrated and tested the robot. Three experiments changed how I judged a successful walk.

[Watch the paired replays](https://3535348582-prog.github.io/miniduck-simulation/#comparison) · [Controller code](../work/steel_will_support_20261204/controllers/) · [中文说明](../README.md)

## Terrain transitions

In run 619012 the original controller fell at 187.98 s. The walking network and map have matching SHA-256 hashes in both runs. I changed the high-level command selection at terrain transitions. The controller checks a local height profile on a known route, copies the simulator state and tries candidate commands at three sliding-friction multipliers (0.90, 0.92 and 1.00).

At this valley, a candidate must advance at least 0.30 m in each forecast, stay within 0.15 m of the lane centre at the forecast endpoint and keep peak tilt at or below 47°. At 186.60 s the controller selected 0.032 m/s and a cadence multiplier of 0.88. The most restrictive predictions were 0.333 m of advance and 41.43° peak tilt. The revised run finished the course. These thresholds depend on the terrain and the simulator.

![Matching simulation times around the valley](assets/tilt-619012.svg)

I took the final three seconds of the V100 run and matched all 76 archived samples by simulation time. For a unit base quaternion in MuJoCo order (w, x, y, z), tilt from vertical is `acos(1 − 2(x² + y²))`. At the last paired sample the original body was tilted 76.59° and the revised one 39.22°. These are measurements at a shared instant. The forecast peak above is a separate quantity.

Run `python tools/compare_recovery.py` from the repository root with NumPy installed. It checks the actor and layout hashes, timestamps, pre-intervention tilt and saved figure. It reads existing traces without running new physics.

I also started a fresh 190 s MuJoCo run from the original start, covering the first valley. The 4,750 pose samples, 9,500 gait commands, path and phase matched the corresponding prefix of the archived V103 run element by element. With the matching course assets, [repeat this check](../README.md) using `--replay`. The run deliberately ends before the finish line.

[Original run](../results/steel-will-20261204-full/cases/619012/result.json) · [Revised run](../results/steel-will-20261204-three-recovery/cases/619012/result.json) · [Forecast implementation](../work/steel_will_support_20261204/tools/transition_forecast.py) · [Three known failures and one regression control](../results/steel-will-20261204-three-recovery/)

## M145

For the separate six-command task I started from a supplied policy. I trained residual corrections with PPO at an earlier stage, froze M136 and fitted two estimators for M145. They estimate changes in the simulated plant and score hip and ankle offsets. I tuned phase and command mapping by evolutionary search. The policy consumes 75 observations at 50 Hz and produces ten joint actions.

The hardest development suite changed the command history. Each direction had 56 paired cases. A gain means M136 failed a full-gait check and M145 passed the same case. A loss means the reverse.

| Direction | M136 | M145 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Forward | 39 | 50 | 14 | 3 |
| Backward | 42 | 51 | 11 | 2 |
| Step left | 50 | 56 | 6 | 0 |
| Step right | 56 | 56 | 0 | 0 |
| Turn left | 43 | 50 | 12 | 5 |
| Turn right | 32 | 49 | 19 | 2 |
| Total | 262 | 312 | 62 | 12 |

Across all six development suites M145 passed **783/816** full-gait checks, up from **718/816**. These cases guided selection and include 72 repeated controls. The checks cover progress, alternating footfalls, drift, swing height, duration, cadence and symmetry.

I froze M145 and tested six commands under ten new seeds. All 60 runs stayed upright. Only **33/60** met the full criteria, including 16/30 under sensor bias and 17/30 under combined disturbances. Half of the 40 translation trials drifted more than 5 cm. Both disturbances and seeds changed. My next test would hold the seeds fixed and vary one disturbance at a time.

## Hardware

An early trial ended with a torque-release request. I first suspected that the stop itself had caused the fall. Replaying 43 matched targets in MuJoCo changed my diagnosis. At 0.42 s the pitch gap was 0.52°. It had grown to 23.93° before the request at 0.859 s. The robot was already tipping forward. That timing alone cannot tell us whether actuator lag, compliance or foot contact caused the divergence.

For the timed run we returned to the course policy in Duck.zip. We changed the servo speed setting and starting stance together. The robot walked forwards over a straight two-metre track in just over 27 seconds, timed by a teaching assistant. I did not record all attempts or a race-day checksum. This is one team result. M145 was evaluated separately in simulation.

The terrain study above is reproducible from the public traces. The M145 and hardware sections summarise our project records. Course assets, submission weights, personal documents and raw hardware logs remain private.
