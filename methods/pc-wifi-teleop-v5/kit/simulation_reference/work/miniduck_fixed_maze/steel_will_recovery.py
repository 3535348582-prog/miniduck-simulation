"""Intervene near a predicted slope fall with bounded native-model previews."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
import os
from threading import local
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluate import A, mujoco
from slope_preview import BalancePreview, PATTERNS, STATE


class SlopeRecovery(BalancePreview):
    """Preserve the frozen actor unless a short continuation predicts loss of balance."""

    horizon = 30
    perturbations = tuple(np.asarray(scale * row, dtype=np.float32)
                          for scale in (-.36, .36) for row in PATTERNS[:8])

    def __init__(self, actor, navigator, surface, sequence=False, support_feedback=False, match_cadence=False):
        super().__init__(actor, navigator)
        self.surface = surface
        self.sequence = sequence
        self.support_feedback = support_feedback
        self.match_cadence = match_cadence
        if support_feedback:
            self.extra_risk = self.support_risk
            self.horizon = 33
        if sequence:
            self.horizon = 48
        self.next_scan = 0
        self.log = []
        self.tick = 0
        count = min(8, max(1, int(os.environ.get("MINIDUCK_PREVIEW_WORKERS", "1"))))
        self.pool = ThreadPoolExecutor(max_workers=count) if count > 1 else None
        self.workers = local()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()

    def worker_physics(self):
        if self.pool is None:
            return None
        if not hasattr(self.workers, "data"):
            self.workers.data = mujoco.MjData(A.model)
        return self.workers.data

    def score_sequence(self, job):
        command, reference, moves = job
        residual = np.vstack((moves, np.zeros(10, dtype=np.float32)))
        return self.evaluate(command, reference, residual, self.horizon, scratch=self.worker_physics())

    def score_correction(self, job):
        command, reference, residual, rate = job
        return self.evaluate(command, reference, residual, self.horizon, rate,
                             steady_rate=self.nominal_phase_rate(), scratch=self.worker_physics())

    def nominal_phase_rate(self):
        matched = self.match_cadence or getattr(self.nav, "terminal_climb_active", False)
        return self.nav.phase_rate if matched else 1.

    def back_margin(self, data, forward_x, forward_y):
        stance = [contact.pos for contact in data.contact if contact.dist <= 0. and (
            (contact.geom1 in A.feet and contact.geom2 in A.ground)
            or (contact.geom2 in A.feet and contact.geom1 in A.ground))]
        if not stance:
            return None
        mujoco.mj_subtreeVel(A.model, data)
        root = int(A.model.jnt_bodyid[A.model.joint("floating_base").id])
        com = data.subtree_com[root]
        vel = data.subtree_linvel[root]
        foot = np.asarray(stance)
        fall_time = math.sqrt(max(.06, com[2] - foot[:, 2].mean()) / 9.81)
        capture = com[:2] + fall_time * vel[:2]
        plane = np.array((forward_x, forward_y))
        return float(capture @ plane - np.min(foot[:, :2] @ plane))

    def support_risk(self, data, forward_x, forward_y):
        margin = self.back_margin(data, forward_x, forward_y)
        if margin is None:
            return .18
        return 3.0 * (max(0., .024 - margin) / .055) ** 2

    def nominal_risk(self):
        matrix = A.data.site_xmat[A.imu].reshape(3, 3)
        pitch = math.degrees(math.atan2(-matrix[2, 0], matrix[2, 2]))
        tilt = math.degrees(math.acos(float(np.clip(matrix[2, 2], -1., 1.))))
        if self.surface == "down":
            return tilt > 35.5 or pitch > 34.
        if self.support_feedback:
            yaw = self.nav.heading_reference
            margin = self.back_margin(A.data, math.cos(yaw), math.sin(yaw))
            return pitch < 23. or (margin is not None and margin < .025)
        return tilt > 37. or pitch < (31. if self.sequence else 26.)

    def find_sequence(self, command, reference, baseline_tilt):
        # Three six-tick blocks followed by the frozen actor. Only the first
        # block is applied before measuring the live state again.
        patterns = PATTERNS[[0, 1, 2, 5]]
        mean = np.zeros((3, len(patterns)), dtype=np.float32)
        best = None
        for noise in (.32, .20):
            ranked = []
            candidates = self.rng.normal(mean, noise, (16, *mean.shape))
            actions = np.clip(candidates @ patterns, -.66, .66).astype(np.float32)
            jobs = [(command, reference, moves) for moves in actions]
            scores = map(self.score_sequence, jobs) if self.pool is None else self.pool.map(self.score_sequence, jobs)
            for candidate, moves, (cost, tilt) in zip(candidates, actions, scores):
                self.candidate_evaluations += 1
                rank = cost + .08 * max(0., tilt - 36.)
                ranked.append((rank, candidate))
                improves = tilt <= baseline_tilt - 2. or (
                    self.support_feedback and baseline_tilt < 52. and tilt <= baseline_tilt)
                if tilt < 59. and improves and (best is None or rank < best[0]):
                    best = (rank, tilt, moves[0].copy(), 1., cost)
            winners = sorted(ranked, key=lambda row: row[0])[:4]
            mean = np.mean([candidate for _, candidate in winners], axis=0)
        return best

    def __call__(self, obs):
        raw = self.baseline_infer(obs)
        self.tick += 1
        ref = self.nav.heading_reference
        active = self.active(obs, ref)
        if not active:
            self.remaining = 0
            return raw
        if self.remaining > 0:
            self.remaining -= 1
            self.applied += 1
            self.nav.phase_rate = self.phase_rate
            return np.clip(raw + self.residual, -1., 1.)
        if self.tick < self.next_scan or not self.nominal_risk():
            return raw

        self.next_scan = self.tick + 4
        if self.state is None:
            self.initialize()
        mujoco.mj_getState(A.model, A.data, self.state, STATE)
        command = obs[6:9]
        nominal = np.zeros(10, dtype=np.float32)
        rate = self.nominal_phase_rate()
        cost, tilt = self.evaluate(command, ref, nominal, self.horizon, rate, steady_rate=rate)
        self.forecasts += 1
        armed_support = self.support_feedback and cost > .16
        if tilt < (44. if self.sequence else 48.) and not armed_support:
            return raw

        best = None
        if self.sequence:
            best = self.find_sequence(command, ref, tilt)
        else:
            candidates = [(command, ref, delta, rate) for delta in self.perturbations for rate in (.8, 1.2)]
            scores = map(self.score_correction, candidates) if self.pool is None else self.pool.map(
                self.score_correction, candidates)
            for (_, _, delta, rate), (score, predicted) in zip(candidates, scores):
                self.candidate_evaluations += 1
                improve_tilt = predicted <= tilt - 3.
                improve_support = armed_support and predicted <= tilt + 2. and score < cost - .12
                if predicted >= 62. or not (improve_tilt or improve_support):
                    continue
                priority = score + .05 * max(0., predicted - 40.)
                if best is None or priority < best[0]:
                    best = (priority, predicted, delta, rate, score)
        self.log.append(dict(t_s=float(A.data.time), x_m=float(A.data.qpos[0]),
                             baseline_tilt=tilt, baseline_cost=cost,
                             selected_tilt=best[1] if best else None,
                             selected_rate=best[3] if best else None))
        if best is None:
            return raw
        _, _, self.residual, self.phase_rate, _ = best
        self.remaining = 5 if self.sequence else 6
        self.applied += 1
        self.nav.phase_rate = self.phase_rate
        return np.clip(raw + self.residual, -1., 1.)

    def active(self, obs, reference):
        return (self.nav.surface == self.surface and abs(self.nav.near_grade) > 4.4
                and reference is not None and obs[6] > .02 and abs(obs[8]) < .005)


class FlatPaceRecovery(SlopeRecovery):
    """Keep the scheduled pace unless live roll or pitch starts to diverge."""

    horizon = 40

    def __init__(self, actor, navigator, all_flat=False):
        super().__init__(actor, navigator, "flat")
        self.all_flat = all_flat

    def active(self, obs, reference):
        in_maze = getattr(self.nav, "branch", None) is not None and not self.nav.branch_finished
        return (self.nav.surface == "flat" and (self.nav.in_pace_zone or self.all_flat)
                and not in_maze and reference is not None
                and obs[6] > .038 and abs(obs[8]) < .005)

    def nominal_risk(self):
        matrix = A.data.site_xmat[A.imu].reshape(3, 3)
        pitch = math.degrees(math.atan2(-matrix[2, 0], matrix[2, 2]))
        roll = math.degrees(math.atan2(matrix[2, 1], matrix[2, 2]))
        gyro = A.sensor("gyro")
        return (pitch > 33. or (pitch > 28. and gyro[1] > 1.55)
                or (pitch < 20. and gyro[1] < -.85)
                or (abs(roll) > 15. and roll * gyro[0] > 13.))


class EarlyDescentRecovery(SlopeRecovery):
    """Account for forward support and outward roll before pitch diverges."""

    def __init__(self, actor, navigator):
        super().__init__(actor, navigator, "down", support_feedback=True)
        self.horizon = 37

    def support_risk(self, data, forward_x, forward_y):
        front_clearance = self.back_margin(data, -forward_x, -forward_y)
        if front_clearance is None:
            return .10
        return 1.35 * (max(0., -.008 - front_clearance) / .065) ** 2

    def nominal_risk(self):
        attitude = A.data.site_xmat[A.imu].reshape(3, 3)
        pitch = math.degrees(math.atan2(-attitude[2, 0], attitude[2, 2]))
        roll = math.degrees(math.atan2(attitude[2, 1], attitude[2, 2]))
        gyro = A.sensor("gyro")
        return (super().nominal_risk() or (pitch > 28.5 and gyro[1] > .85)
                or (abs(roll) > 15 and roll * gyro[0] > 13))


class RoughGroundRecovery(FlatPaceRecovery):
    """Preview foothold transitions while the measured depression is underfoot."""

    horizon = 39

    def __init__(self, actor, navigator, capture_feedback=False):
        super().__init__(actor, navigator)
        self.capture_feedback = capture_feedback
        if capture_feedback:
            self.support_feedback = True
            self.extra_risk = self.rough_support_risk

    def nominal_phase_rate(self):
        return self.nav.phase_rate if self.capture_feedback else 1.

    def rough_support_risk(self, data, forward_x, forward_y):
        rear = self.back_margin(data, forward_x, forward_y)
        front = self.back_margin(data, -forward_x, -forward_y)
        if rear is None or front is None:
            return .12
        return (1.5 * (max(0., .006 - rear) / .060) ** 2
                + .8 * (max(0., -.015 - front) / .060) ** 2)

    def active(self, obs, reference):
        return (self.nav.surface == "flat" and A.data.time <= self.nav.rough_until + .70
                and reference is not None and obs[6] > .025 and abs(obs[8]) < .005)

    def nominal_risk(self):
        return True


class ToePacePreview(SlopeRecovery):
    """Compare pace and cadence from the live state before releasing a steep descent."""

    horizon = 63

    def __init__(self, actor, navigator):
        super().__init__(actor, navigator, "down")
        self.until = -1.
        self.selection = None
        self.minimum_forecast_tilt = 39.

    def forecast_pace(self, job):
        vx, vy, yaw, reference, rate = job
        command = np.asarray((vx, vy, yaw), dtype=np.float32)
        return self.evaluate(command, reference, self.residual, self.horizon, rate=rate,
                             steady_rate=rate, scratch=self.worker_physics())

    def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
        now = float(A.data.time)
        if command.vx <= .02 or abs(command.yaw_rate) >= .005 or self.nav.heading_reference is None:
            self.selection = None
            return command
        if max_vx is not None and self.selection is not None and self.selection[0] > max_vx:
            self.until = now
        if minimum_forecast_tilt != self.minimum_forecast_tilt:
            self.minimum_forecast_tilt = minimum_forecast_tilt
            self.until = now
        if now >= self.until:
            self.until = now + .14
            self.selection = None
            if self.state is None:
                self.initialize()
            mujoco.mj_getState(A.model, A.data, self.state, STATE)
            ref = self.nav.heading_reference
            nominal = (command.vx, command.vy, command.yaw_rate, ref, self.nav.phase_rate)
            baseline = self.forecast_pace(nominal)
            self.forecasts += 1
            if baseline[1] >= minimum_forecast_tilt:
                rates = (.84, 1.08, 1.24)
                if self.nav.phase_rate > 1.27:
                    rates += (self.nav.phase_rate,)
                speeds = (.031, .041, .052, .062)
                if max_vx is not None:
                    speeds = tuple(dict.fromkeys(min(vx, max_vx) for vx in speeds))
                jobs = [(vx, command.vy, command.yaw_rate, ref, rate)
                        for vx in speeds for rate in rates]
                scores = map(self.forecast_pace, jobs) if self.pool is None else self.pool.map(self.forecast_pace, jobs)
                best = min(zip(scores, jobs), key=lambda r: (r[0][1] > 53.,
                           r[0][0] + .07 * max(0., r[0][1] - 35.)))
                self.candidate_evaluations += len(jobs)
                (cost, tilt), selected = best
                safer = tilt < baseline[1] - 1.
                cheaper = minimum_forecast_tilt == 39. and cost < baseline[0] - .20
                if tilt < 56. and (safer or cheaper):
                    self.selection = selected[0], selected[-1], selected[-2]
                    self.log.append(dict(t_s=now, x_m=float(A.data.qpos[0]), baseline_tilt=baseline[1],
                                         selected_tilt=tilt, vx_m_s=selected[0], cadence=selected[-1]))
        if self.selection is None:
            return command
        vx, rate, heading = self.selection
        self.nav.phase_rate = rate
        self.nav.heading_reference = heading
        self.applied += 1
        return replace(command, vx=vx)


class PlateauSlopeRecovery(SlopeRecovery):
    """Replan support-side joint targets around a steep plateau."""

    def __init__(self, actor, navigator, surface="up"):
        from slope10_predictive_snapshots_20261123 import choices

        super().__init__(actor, navigator, surface, support_feedback=True, match_cadence=True)
        self.horizon = 43
        self.moves = tuple(delta for _, delta in choices(kinematic=True))

    def support_risk(self, data, forward_x, forward_y):
        if self.surface == "up":
            return super().support_risk(data, forward_x, forward_y)
        front = self.back_margin(data, -forward_x, -forward_y)
        if front is None:
            return .12
        return 2.1 * (max(0., -.004 - front) / .056) ** 2

    def __call__(self, obs):
        raw = self.baseline_infer(obs)
        ref = self.nav.heading_reference
        if ref is None or obs[6] <= .02 or abs(obs[8]) >= .005:
            self.remaining = 0
            return raw
        if self.remaining <= 0:
            if self.state is None:
                self.initialize()
            mujoco.mj_getState(A.model, A.data, self.state, STATE)
            command = obs[6:9]
            steady = self.nav.phase_rate
            jobs = [(command, ref, delta, steady) for delta in self.moves]
            scores = map(self.score_correction, jobs) if self.pool is None else self.pool.map(self.score_correction, jobs)
            ranked = list(zip(scores, jobs))
            self.forecasts += 1
            self.candidate_evaluations += len(ranked)
            def risk(row):
                cost, tilt = row[0]
                return tilt >= 57., cost + .07 * max(0., tilt - 38.)

            _, selected = min(ranked, key=risk)
            delta = selected[2]
            alternate = [(command, ref, delta, rate) for rate in (.91, 1.12, 1.40)]
            scores = map(self.score_correction, alternate) if self.pool is None else self.pool.map(self.score_correction, alternate)
            ranked.extend(zip(scores, alternate))
            self.candidate_evaluations += len(alternate)
            (cost, tilt), (_, _, delta, rate) = min(ranked, key=risk)
            if tilt > 57.:
                sequence = self.find_sequence(command, ref, tilt)
                if sequence is not None:
                    _, tilt, delta, rate, cost = sequence
            self.phase_rate, self.residual, self.remaining = rate, delta, 6
            self.log.append(dict(t_s=float(A.data.time), x_m=float(A.data.qpos[0]),
                                 predicted_tilt=tilt, cost=cost, cadence=rate))
        self.remaining -= 1
        self.nav.phase_rate = self.phase_rate
        self.applied += bool(np.any(self.residual))
        return np.clip(raw + self.residual, -1., 1.)


class DepressionRecovery(PlateauSlopeRecovery):
    """Plan the next foothold across both edges of a mandatory depression."""

    def __init__(self, actor, navigator):
        super().__init__(actor, navigator, "flat")
        self.horizon = 49

    support_risk = RoughGroundRecovery.rough_support_risk


class UphillFeedback:
    """Low-cost, fitted sagittal action residual for an already trained actor."""

    def __init__(self, actor, navigator, parameters):
        self.infer = actor.infer
        self.navigator = navigator
        self.hip, self.ankle, self.pitch_gain, self.gyro_gain, self.knee, self.cadence = parameters

    def __call__(self, obs):
        raw = self.infer(obs)
        grade = self.navigator.near_grade
        if grade <= 4.4 or self.navigator.surface != "up" or obs[6] <= .02 or abs(obs[8]) > .005:
            return raw
        weight = float(np.clip((grade - 4.4) / 4.4, 0., 1.))
        imu = A.data.site_xmat[A.imu].reshape(3, 3)
        pitch = math.atan2(-imu[2, 0], imu[2, 2])
        error = float(np.clip((.49 - pitch) / .31, -1., 1.))
        rate = float(np.clip(A.sensor("gyro")[1] / 3.5, -1., 1.))
        hip = .6 * self.hip + .75 * self.pitch_gain * error + .55 * self.gyro_gain * rate
        correction = np.array([0., 0., hip, .40 * self.knee, .45 * self.ankle,
                               0., 0., -hip, .40 * self.knee, .45 * self.ankle], dtype=np.float32)
        self.navigator.phase_rate = 1. + .32 * weight * self.cadence
        return np.clip(raw + np.clip(weight * correction, -.75, .75), -1., 1.)


class LegacyEntryTransfer:
    """Port the proven standalone entry planner without assuming its 5 m coordinates."""

    def __init__(self, actor, navigator, start_x, end_x, center_y, speed=.035):
        import slope10_predictive_snapshots_20261123 as legacy

        self.module = legacy
        self.navigator = navigator
        self.center_y = center_y
        self.speed = speed
        self.actor = actor
        config = SimpleNamespace(goal_xy=(end_x, center_y))
        self.planner = legacy.EntryPlanner(actor, config, start_x, end_x, False, 18, None,
                                           None, False, 6, False, False, True)
        # The live runtime wraps both methods for navigation. A cloned actor
        # needs its own bound methods and its own action and target histories.
        self.planner.template.__dict__.pop("build", None)
        self.planner.template.__dict__.pop("commit", None)

    def forecast_command(self, x, y, config):
        speed = self.speed
        limit = .45 * speed
        side = float(np.clip(self.center_y - y, -limit, limit))
        return self.module.MotionCommand(speed, side, 0., 1., "p070")

    def __call__(self, obs):
        if self.navigator.surface != "up" or obs[6] <= .02 or abs(obs[8]) > .005:
            self.planner.remaining = 0
            return self.planner.forward(obs)
        with patch.object(self.module, "p070_command", self.forecast_command):
            action = self.planner.infer(obs)
        self.navigator.phase_rate = self.planner.phase_rate
        return action
