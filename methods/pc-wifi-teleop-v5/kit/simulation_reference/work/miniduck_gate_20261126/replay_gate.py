"""Replay a captured crest snapshot with the original scan phase.

Fixes over the first replay entry:
- The frozen run_case starts its 5-tick range-scan phase at replay tick 0; the
  snapshot was taken at global tick 5782 (phase 2). This entry recomputes scans
  at the original global phase (tick % 5 == 0 of the original time base) and
  ignores the runner-phase hits, so the continuation matches the source chain.
- Pulse candidates are scored on the same 35-tick horizon, from the same saved
  state, on top of the V8 incumbent residual and phase rate, with the same
  six-frame envelope used at deployment. Nominal is scored the same way with a
  zero pulse, so scores are comparable.
"""

import argparse
import copy
import json
import math
import os
import pickle
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
WORK = PROJECT / "work"


def configure(classroom, runtime_assets):
    assets = WORK / "miniduck_native_gate_20261123"
    os.environ.update(
        MINIDUCK_ROOT=str(runtime_assets),
        MINIDUCK_TRAINING=str(classroom),
        MINIDUCK_ASSET_ROOT=str(classroom),
        MINIDUCK_XML_DIR=str(classroom / "training/adapted/playground/open_duck_mini_v2/xmls"),
        OPENBLAS_NUM_THREADS="1",
    )
    sys.path[:0] = [str(WORK / "miniduck_fixed_maze"), str(WORK), str(assets),
                    str(WORK / "slope10_final_candidate_v1_20261123"),
                    str(classroom / "training")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--runtime-assets", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("nominal", "pulse", "force", "selector"), default="nominal")
    parser.add_argument("--selector-weights", type=Path)
    parser.add_argument("--risk-gate", type=Path)
    parser.add_argument("--risk-threshold", type=float)
    parser.add_argument("--benefit-weights", type=Path)
    parser.add_argument("--force-pattern", type=int, default=-1)
    parser.add_argument("--force-scale", type=float, default=-.24)
    parser.add_argument("--force-len", type=int, default=6)
    parser.add_argument("--force-at-decision", action="store_true")
    parser.add_argument("--label", required=True)
    parser.add_argument("--threshold-deg", type=float, default=55.)
    parser.add_argument("--inc-tilt-deg", type=float, default=55.)
    parser.add_argument("--inc-score", type=float, default=15.)
    parser.add_argument("--posture-tilt-deg", type=float, default=35.)
    parser.add_argument("--angular-speed", type=float, default=1.0)
    parser.add_argument("--consecutive-hard", type=int, default=3)
    parser.add_argument("--gate-mode", choices=("consecutive", "single"), default="consecutive")
    parser.add_argument("--pulse-len", type=int, choices=(6, 12), default=6)
    parser.add_argument("--max-pulses", type=int, default=1)
    parser.add_argument("--descent-window-s", type=float, default=9.)
    parser.add_argument("--cooldown-ticks", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=35.)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    configure(args.classroom, args.runtime_assets)
    import center_exit_recovery as recovery
    import center_exit_test as course
    import evaluate as ev
    from slope_preview import PATTERNS

    with args.snapshot.open("rb") as stream:
        saved = pickle.load(stream)
    if saved["map_sha256"] != course.sha(course.MAP) or saved["actor_sha256"] != course.sha(course.BASE):
        raise ValueError("snapshot map/actor mismatch")
    layout = json.loads(course.MAP.read_text(encoding="utf-8"))
    if "terrain" not in layout:
        raise ValueError("expected terrain layout for range scans")
    STATE = course.mujoco.mjtState.mjSTATE_INTEGRATION
    ENVELOPE6 = (1., 1., .8, .6, .4, .2)
    ENVELOPE12 = (1., .95, .9, .85, .8, .75, .65, .55, .45, .35, .25, .15)
    ENVELOPE = ENVELOPE6 if args.pulse_len == 6 else ENVELOPE12
    PULSE_TICKS = len(ENVELOPE)
    np = course.np
    risk_gate = None
    benefit = None
    if args.benefit_weights:
        benefit = json.loads(args.benefit_weights.read_text(encoding='utf-8'))
        for key in ('scales', 'centers', 'coefficients'):
            benefit[key] = np.asarray(benefit[key], dtype=np.float64)
    if args.risk_gate:
        risk_gate = json.loads(args.risk_gate.read_text(encoding="utf-8"))
        risk_gate['threshold'] = (risk_gate['threshold'] if args.risk_threshold is None
                                  else args.risk_threshold)
        for key in ('w1', 'b1', 'w2', 'scales'):
            risk_gate[key] = np.asarray(risk_gate[key], dtype=np.float64)
    SELECTOR = None
    if args.mode == "selector":
        if args.selector_weights is None:
            raise ValueError("--selector-weights is required in selector mode")
        _weights = json.loads(args.selector_weights.read_text(encoding="utf-8"))
        _values = _weights["weights"] if "weights" in _weights else _weights["weights_after"]
        _specs = {int(k): v for k, v in (_weights.get("actions") or {}).items()}
        if not _specs:
            _specs = {0: {"pattern": -1, "scale": 0., "pulse_len": 0},
                      1: {"pattern": 6, "scale": -.24, "pulse_len": 6},
                      2: {"pattern": 7, "scale": -.24, "pulse_len": 12}}
        SELECTOR = {"W": np.asarray(_values, dtype=np.float64), "specs": _specs}

    class InstrumentedPreview(recovery.ExitBalancePreview):
        nominal = None

        def evaluate(self, command, reference, residual, horizon, *a, **k):
            score, tilt = super().evaluate(command, reference, residual, horizon, *a, **k)
            if (np.ndim(residual) == 1 and np.allclose(residual, 0.) and horizon == 35):
                self.nominal = {"score": float(score), "tilt_deg": float(tilt),
                                "t": float(course.A.data.time)}
            return score, tilt

        def evaluate_incumbent(self, command, reference, residual, phase_rate, pulse,
                               horizon=35):
            """Same loop as BalancePreview.evaluate, on top of the incumbent residual.

            The only addition is a six-frame additive pulse applied after the
            incumbent residual and before the action target, matching deployment.
            """
            data = self.data
            course.mujoco.mj_setState(course.A.model, data, self.state, STATE)
            course.mujoco.mj_forward(course.A.model, data)
            branch = copy.copy(self.actor)
            cls = type(branch)
            baseline_xy = data.qpos[:2].copy()
            c, s = math.cos(reference), math.sin(reference)
            worst = 0.
            risk = 0.
            forward_limit = getattr(self.nav, "preview_forward_limit", .22)
            progress_weight = getattr(self.nav, "preview_progress_weight", 8.)
            residual = np.asarray(residual)
            for tick in range(horizon):
                rot = data.site_xmat[course.A.imu].reshape(3, 3)
                heading = math.atan2(rot[1, 0], rot[0, 0])
                tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
                roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
                pitch = math.degrees(math.atan2(-rot[2, 0], rot[2, 2]))
                forward_speed = c * data.qvel[0] + s * data.qvel[1]
                lateral_speed = -s * data.qvel[0] + c * data.qvel[1]
                unsupported_contact = False
                contacts = np.zeros(2, dtype=np.float32)
                for contact in data.contact:
                    a, b = int(contact.geom1), int(contact.geom2)
                    if (a in course.A.walls and b in course.A.robot_geoms) or (
                            b in course.A.walls and a in course.A.robot_geoms):
                        unsupported_contact = True
                    robot = b if a in self.support else a if b in self.support else -1
                    if robot in self.feet and contact.dist <= 0.:
                        contacts[self.feet[robot]] = 1.
                    elif robot in course.A.robot_geoms:
                        unsupported_contact = True
                if unsupported_contact or tilt > 68. or data.qpos[2] < .056:
                    return 20. - tick / horizon, 90.
                worst = max(worst, tilt)
                risk += (max(0., tilt - 37.) / 17.) ** 2
                risk += .45 * (max(0., abs(roll) - 15.) / 23.) ** 2
                risk += .28 * (max(0., abs(lateral_speed) - .18) / .22) ** 2
                risk += .42 * (max(0., -forward_speed - .05) / .20) ** 2
                if forward_limit == .22:
                    risk += .42 * (max(0., forward_speed - forward_limit) / .20) ** 2
                else:
                    risk += .70 * (max(0., forward_speed - forward_limit) / .10) ** 2
                risk += .50 * (max(0., abs(course.wrap(heading - reference)) - .12) / .52) ** 2
                risk += .55 * (max(11. - pitch, pitch - 36., 0.) / 24.) ** 2
                gyro, accel = (data.sensordata[spec.adr[0]:spec.adr[0] + spec.dim[0]]
                               for spec in self.sensors)
                branch.targets = np.asarray(data.ctrl, dtype=np.float32)
                obs = cls.build(branch, gyro, accel, command, data.qpos[course.A.qaddr],
                                data.qvel[course.A.daddr], contacts, heading=heading)
                error = float(np.clip(course.wrap(heading - reference), -.40, .40))
                obs[-2:] = [math.sin(error), math.cos(error)]
                raw = self.baseline_infer(obs)
                if residual.ndim == 2:
                    raw = np.clip(raw + residual[min(tick // 6, len(residual) - 1)], -1, 1)
                elif tick < 7:
                    raw = np.clip(raw + residual, -1, 1)
                if pulse is not None and tick < len(pulse):
                    raw = np.clip(raw + pulse[tick], -1, 1)
                target = branch.target(raw)
                phase = branch.phase
                cls.commit(branch, raw, target)
                if tick < 7:
                    branch.phase = (phase + phase_rate) % branch.contract["phase_period_steps"]
                data.ctrl[:] = target
                course.mujoco.mj_step(course.A.model, data, nstep=10)
                course.mujoco.mj_forward(course.A.model, data)
            dx, dy = data.qpos[:2] - baseline_xy
            ahead = c * dx + s * dy
            side = -s * dx + c * dy
            action_size = float(np.linalg.norm(residual)) / max(
                1, math.sqrt(residual.shape[0]) if residual.ndim == 2 else 1)
            return (risk / horizon + 1.5 * abs(side) - progress_weight * ahead
                    + .08 * float(np.linalg.norm(data.qvel[3:5]))
                    + .13 * action_size), worst

    class ReplayPilot(recovery.RecoveringCenterPilot):
        use_preview = sequence_driving = True
        max_seconds = args.max_seconds
        pulses = None
        nominal_log = None
        incumbent_log = None
        scan_ticks = None
        original_scans = None

        def __init__(self, goal, profile):
            super().__init__(goal, profile)
            vars(self).update(copy.deepcopy(saved["nav"]))
            self.pulses = []
            self.nominal_log = []
            self.incumbent_log = []
            self.scan_ticks = []
            self.original_scans = [int(t) for t in saved.get("scan_ticks", [])]
            self._descent_until = None
            self._hard_run = 0
            self._applied = 0
            self._gate_consumed = False
            self._pulse_left = 0
            self._pulse_pattern = None
            self._pulse_scale = 0.
            self._pulse_envelope = ENVELOPE
            self._cooldown = 0
            _PILOT[0] = self

        def command(self, pose, t, hits=None):
            tick = int(round(float(t) / .02))
            if tick % 5 == 0:
                hits = ev.observe_ranges(pose, getattr(self, "sensor_range", ev.RANGE_M), True)
                self.scan_ticks.append(tick)
            else:
                hits = None
            return super().command(pose, t, hits)

        def configure_policy(self, actor):
            super().configure_policy(actor)
            self.preview = InstrumentedPreview(actor, self)
            self.preview.baseline_infer = type(actor).infer.__get__(actor)
            self.preview.sequence_search = self.sequence_driving
            actor.infer = self.preview
            inner = actor.infer
            pilot = self

            def infer(obs):
                action = inner(obs)
                entry = pilot._after_decision(obs)
                if args.mode == "nominal":
                    return action
                if args.mode == "force":
                    return pilot._force_pulse(action, entry)
                if args.mode == "selector":
                    return pilot._selector_pulse(action, entry, SELECTOR)
                return pilot._maybe_pulse(obs, action, PATTERNS, entry)

            actor.infer = infer
            reset = actor.reset

            def restore():
                reset()
                vars(actor).update(copy.deepcopy(saved["policy"]))
                course.mujoco.mj_setState(course.A.model, course.A.data, saved["integration"], STATE)
                course.mujoco.mj_forward(course.A.model, course.A.data)
                course.A.data.qacc_warmstart[:] = saved["warmstart"]
                pilot.preview.initialize()
                vars(pilot.preview).update(copy.deepcopy(saved["preview"]))
                pilot._pulse_left = 0
                pilot._cooldown = 0
                pilot._pulse_pattern = None
                pilot._pulse_envelope = ENVELOPE
                pilot._hard_run = 0
                pilot._descent_until = None
                pilot._applied = 0
                pilot._gate_consumed = False

            actor.reset = restore

        def _posture(self):
            data = course.A.data
            rot = data.site_xmat[course.A.imu].reshape(3, 3)
            tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
            roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
            pitch = math.degrees(math.atan2(-rot[2, 0], rot[2, 2]))
            angular = float(np.linalg.norm(data.qvel[3:6]))
            return tilt, roll, pitch, angular

        def _in_descent(self, t):
            surface = getattr(self, "last_surface", None)
            gd = getattr(self, "grade_direction", None)
            grade = max(abs(getattr(self, "grade", 0.)), getattr(self, "approach_grade", 0.))
            now = surface == "downhill" or (gd is not None and gd < 0 and 5.8 <= grade <= 8.4)
            if now and self._descent_until is None:
                self._descent_until = t + args.descent_window_s
            return bool(self._descent_until is not None and t <= self._descent_until)

        def _after_decision(self, obs):
            nominal = self.preview.nominal
            if nominal is None:
                return None
            self.preview.nominal = None
            self.nominal_log.append(nominal)
            t = float(nominal["t"])
            tilt, roll, pitch, angular = self._posture()
            in_window = self._in_descent(t)
            entry = {"t": t, "bare_score": float(nominal["score"]),
                     "bare_tilt_deg": float(nominal["tilt_deg"]),
                     "in_descent_window": in_window,
                     "posture_tilt_deg": round(tilt, 2), "roll_deg": round(roll, 2),
                     "pitch_deg": round(pitch, 2),
                     "angular_speed_rad_s": round(angular, 3),
                     "root_z": round(float(course.A.data.qpos[2]), 4),
                     "u_m": round(float(3.31 - course.A.data.qpos[0]), 3)}
            if in_window:
                command = np.asarray(obs[6:9], np.float32)
                reference = self.heading_reference
                if reference is not None:
                    score, tilt_pred = self.preview.evaluate_incumbent(
                        command, reference, self.preview.residual, self.preview.phase_rate, None)
                    entry["incumbent_score"] = float(score)
                    entry["incumbent_tilt_deg"] = float(tilt_pred)
                    hard = score >= args.inc_score or tilt_pred >= 90.
                    self._hard_run = self._hard_run + 1 if hard else 0
                    entry["hard_run"] = self._hard_run
                    self.incumbent_log.append(dict(entry))
                    if risk_gate is not None or benefit is not None:
                        previous = self.incumbent_log[max(0, len(self.incumbent_log) - 4)]
                        values = [entry[key] for key in ('roll_deg', 'pitch_deg', 'angular_speed_rad_s',
                                                       'root_z', 'incumbent_score', 'incumbent_tilt_deg')]
                        dt = entry['t'] - previous['t']
                        values.extend((entry[key] - previous[key]) / dt if dt > 0 else 0.
                                      for key in ('roll_deg', 'pitch_deg', 'angular_speed_rad_s', 'root_z'))
                        if risk_gate is not None:
                            x = np.asarray(values) / risk_gate['scales']
                            hidden = np.tanh(x @ risk_gate['w1'] + risk_gate['b1'])
                            logit = hidden @ risk_gate['w2'] + risk_gate['b2']
                            entry['learned_risk'] = float(1 / (1 + np.exp(-np.clip(logit, -40, 40))))
                        if benefit is not None:
                            x = np.asarray(values) / benefit['scales']
                            distance = np.sum((benefit['centers'] - x) ** 2, axis=1)
                            kernel = np.exp(-distance / (2 * benefit['bandwidth'] ** 2))
                            entry['predicted_benefit'] = float(kernel @ benefit['coefficients'])
                            entry['training_similarity'] = float(kernel.max())
                        self.incumbent_log[-1].update(entry)
            return entry

        def _selector_pulse(self, action, entry, selector):
            weights, specs = selector["W"], selector["specs"]
            if self._cooldown > 0:
                self._cooldown -= 1
            if (entry is not None and not self._gate_consumed
                    and entry.get("in_descent_window") and "incumbent_score" in entry):
                legacy_trigger = (entry["incumbent_score"] >= args.inc_score
                        and entry["posture_tilt_deg"] >= args.posture_tilt_deg
                        and entry["angular_speed_rad_s"] >= args.angular_speed)
                learned_trigger = (risk_gate is not None
                                   and entry.get('learned_risk', 0.) >= risk_gate['threshold'])
                trigger = legacy_trigger or learned_trigger
                if benefit is not None:
                    trigger = (entry.get('predicted_benefit', 0.) >= benefit['threshold']
                               and entry.get('training_similarity', 0.) >= benefit['minimum_similarity'])
                if trigger:
                    self._gate_consumed = True
                    x = np.asarray([entry["incumbent_score"] / 20.,
                                    entry["posture_tilt_deg"] / 90.,
                                    entry["angular_speed_rad_s"] / 5., 1.], dtype=np.float64)
                    logits = weights @ x
                    logits -= logits.max()
                    probs = np.exp(logits)
                    probs /= probs.sum()
                    choice = int(np.argmax(probs))
                    spec = specs.get(choice, {"pattern": -1, "scale": 0., "pulse_len": 0})
                    event = dict(entry)
                    event.update({"selector": True, "policy_probs": probs.tolist(),
                                  "choice": choice, "choice_name": spec.get("name", str(choice)),
                                  "legacy_trigger": legacy_trigger, "learned_trigger": learned_trigger})
                    if spec.get("pattern", -1) >= 0:
                        self._pulse_pattern = PATTERNS[spec["pattern"]]
                        self._pulse_scale = float(spec.get("scale", -.24))
                        length = int(spec.get("pulse_len", 6))
                        self._pulse_envelope = ENVELOPE6 if length == 6 else ENVELOPE12
                        self._pulse_left = length
                        self._applied += 1
                        event.update({"applied": True, "pattern": spec["pattern"],
                                      "scale": float(spec.get("scale", -.24)),
                                      "pulse_len": length})
                    else:
                        event.update({"applied": False})
                    self.pulses.append(event)
            if self._pulse_left > 0:
                index = len(self._pulse_envelope) - self._pulse_left
                action = np.clip(np.asarray(action, np.float64)
                                 + self._pulse_scale * self._pulse_pattern
                                 * self._pulse_envelope[index], -1., 1.)
                self._pulse_left -= 1
            return action

        def _force_pulse(self, action, entry):
            if self._cooldown > 0:
                self._cooldown -= 1
            if args.force_at_decision:
                if entry is not None and not self._gate_consumed:
                    self._gate_consumed = True
                    event = dict(entry)
                    if args.force_pattern >= 0:
                        envelope = ENVELOPE6 if args.force_len == 6 else ENVELOPE12
                        self._pulse_pattern = PATTERNS[args.force_pattern]
                        self._pulse_scale = args.force_scale
                        self._pulse_envelope = envelope
                        self._pulse_left = args.force_len
                        self._applied += 1
                        event.update({"forced": True, "at_decision": True, "applied": True,
                                      "pattern": args.force_pattern,
                                      "scale": args.force_scale,
                                      "pulse_len": args.force_len})
                    else:
                        event.update({"forced": True, "at_decision": True, "applied": False})
                    self.pulses.append(event)
                if self._pulse_left > 0:
                    index = len(self._pulse_envelope) - self._pulse_left
                    action = np.clip(np.asarray(action, np.float64)
                                     + self._pulse_scale * self._pulse_pattern
                                     * self._pulse_envelope[index], -1., 1.)
                    self._pulse_left -= 1
                return action
            if (entry is not None and not self._gate_consumed
                    and entry.get("in_descent_window") and "incumbent_score" in entry):
                if (entry["incumbent_score"] >= args.inc_score
                        and entry["posture_tilt_deg"] >= args.posture_tilt_deg
                        and entry["angular_speed_rad_s"] >= args.angular_speed):
                    self._gate_consumed = True
                    event = dict(entry)
                    if args.force_pattern >= 0:
                        envelope = ENVELOPE6 if args.force_len == 6 else ENVELOPE12
                        self._pulse_pattern = PATTERNS[args.force_pattern]
                        self._pulse_scale = args.force_scale
                        self._pulse_envelope = envelope
                        self._pulse_left = args.force_len
                        self._applied += 1
                        event.update({"forced": True, "applied": True,
                                      "pattern": args.force_pattern,
                                      "scale": args.force_scale,
                                      "pulse_len": args.force_len})
                    else:
                        event.update({"forced": True, "applied": False})
                    self.pulses.append(event)
            if self._pulse_left > 0:
                index = len(self._pulse_envelope) - self._pulse_left
                action = np.clip(np.asarray(action, np.float64)
                                 + self._pulse_scale * self._pulse_pattern
                                 * self._pulse_envelope[index], -1., 1.)
                self._pulse_left -= 1
            return action

        def _maybe_pulse(self, obs, action, patterns, entry):
            if self._cooldown > 0:
                self._cooldown -= 1
            if (entry is not None and self._pulse_left == 0 and self._cooldown == 0
                    and entry.get("in_descent_window")
                    and "incumbent_score" in entry):
                if args.gate_mode == "consecutive":
                    unstable = entry.get("hard_run", 0) >= args.consecutive_hard
                    posture = (entry["posture_tilt_deg"] >= args.posture_tilt_deg
                               and entry["angular_speed_rad_s"] >= args.angular_speed)
                    gate_ok = unstable and posture
                else:
                    gate_ok = (not self._gate_consumed
                               and self._applied < args.max_pulses
                               and entry["incumbent_score"] >= args.inc_score
                               and entry["posture_tilt_deg"] >= args.posture_tilt_deg
                               and entry["angular_speed_rad_s"] >= args.angular_speed)
                    if gate_ok:
                        self._gate_consumed = True
                if gate_ok:
                    command = np.asarray(obs[6:9], np.float32)
                    reference = self.heading_reference
                    if reference is not None:
                        incumbent = entry["incumbent_score"]
                        ranked = []
                        for i, pattern in enumerate(patterns):
                            for scale in (-.24, .24):
                                pulse = np.stack([np.asarray(scale * pattern, np.float32)
                                                  * ENVELOPE[k] for k in range(PULSE_TICKS)])
                                score, tilt = self.preview.evaluate_incumbent(
                                    command, reference, self.preview.residual,
                                    self.preview.phase_rate, pulse)
                                ranked.append((score, i, scale, tilt))
                        best = min(ranked, key=lambda item: item[0])
                        event = dict(entry)
                        event.update({"best_score": round(float(best[0]), 4),
                                      "pattern": int(best[1]), "scale": best[2],
                                      "pulse_len": PULSE_TICKS,
                                      "pulse_tilt_deg": round(float(best[3]), 2)})
                        if best[0] < incumbent - .005:
                            self._pulse_pattern = patterns[best[1]]
                            self._pulse_scale = best[2]
                            self._pulse_envelope = ENVELOPE
                            self._pulse_left = PULSE_TICKS
                            self._cooldown = args.cooldown_ticks
                            self._applied += 1
                            event["applied"] = True
                        else:
                            self._cooldown = args.cooldown_ticks
                            event["applied"] = False
                        self.pulses.append(event)
            if self._pulse_left > 0:
                index = len(self._pulse_envelope) - self._pulse_left
                action = np.clip(np.asarray(action, np.float64)
                                 + self._pulse_scale * self._pulse_pattern
                                 * self._pulse_envelope[index], -1., 1.)
                self._pulse_left -= 1
            return action

    metrics = []

    def observe(frame):
        d = frame["data"]
        metrics.append((frame["t"], d.time, d.qpos[0], d.qpos[1], d.qpos[2],
                        -d.qvel[0], d.qvel[1], frame["tilt"], frame["cmd"].vx,
                        *course.A.contacts()))

    args.out.mkdir(parents=True, exist_ok=True)
    row, trace = course.run_case(layout, saved["seed"], "normal", record=True,
                                 navigator_type=ReplayPilot, measure_gait=True,
                                 physical_observer=observe)
    trace["recovery_metrics"] = np.asarray(metrics)
    np.savez_compressed(args.out / "tail.npz", **trace)
    pilot = _PILOT[0]
    report = {
        "label": args.label, "mode": args.mode, "snapshot": str(args.snapshot),
        "snapshot_sha256": course.sha(args.snapshot), "seed": saved["seed"],
        "risk_gate_sha256": course.sha(args.risk_gate) if args.risk_gate else None,
        "risk_threshold": risk_gate['threshold'] if risk_gate else None,
        "benefit_weights_sha256": course.sha(args.benefit_weights) if args.benefit_weights else None,
        "start_time": saved["time"], "start_tick": saved["tick"], "start_u_m": saved["u_m"],
        "threshold_deg": args.threshold_deg, "pulse_ticks": PULSE_TICKS,
        "cooldown_ticks": args.cooldown_ticks,
        "row": row,
        "scan_ticks": pilot.scan_ticks,
        "nominal_forecasts": pilot.nominal_log,
        "incumbent_window": pilot.incumbent_log,
        "gate": {"mode": args.gate_mode, "inc_tilt_deg": args.inc_tilt_deg,
                 "inc_score": args.inc_score,
                 "posture_tilt_deg": args.posture_tilt_deg,
                 "angular_speed": args.angular_speed,
                 "consecutive_hard": args.consecutive_hard,
                 "descending_window_s": args.descent_window_s},
        "pulse_len": PULSE_TICKS,
        "applied_pulses": pilot._applied,
        "pulses": pilot.pulses,
        "max_body_speed_m_s": float(np.max(trace["recovery_metrics"][:, 5])),
        "min_root_z": float(np.min(trace["recovery_metrics"][:, 4])),
        "x_progress_m": float(trace["recovery_metrics"][0, 2] - trace["recovery_metrics"][-1, 2]),
    }
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps({"DONE": {k: report[k] for k in (
        "label", "mode", "start_time", "start_tick", "start_u_m", "threshold_deg",
        "pulses", "min_root_z", "x_progress_m", "scan_ticks")},
        "fell": row["fell"], "seconds": row["seconds"], "max_tilt": row["max_tilt_deg"]},
        ensure_ascii=False), flush=True)


_PILOT = [None]


if __name__ == "__main__":
    main()
