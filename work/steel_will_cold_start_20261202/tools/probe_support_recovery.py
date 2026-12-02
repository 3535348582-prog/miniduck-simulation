"""Screen short joint corrections from recorded native slope states."""

import argparse
from copy import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from miniduck_next_wave import configure, read
from probe_a9_handover import select_snapshot
from probe_finish_and_climb import native_tick, restore
from probe_valley_reentry import init_model


class SupportRecovery:
    pulse_ticks = 6
    horizon = 49

    def __init__(self, ev, preview):
        import numpy as np
        from slope10_predictive_snapshots_20261123 import choices

        self.ev = ev
        self.preview = preview
        nominal = ev.A.model
        lower = copy(nominal)
        for geom in set(ev.A.feet) | set(ev.A.ground):
            lower.geom_friction[geom, 0] *= .90
        self.models = nominal, lower
        self.zero = np.zeros(10, dtype=np.float32)
        self.options = choices(kinematic=True)[1:]
        for name, second in (("roll", 1.), ("cross_roll", -1.)):
            for gain in (-.24, .24):
                delta = self.zero.copy()
                delta[[1, 6]] = gain, gain * second
                self.options.append((f"{name}_{gain:+.2f}", delta))

    def assess(self, command, reference, rate, pulse):
        import numpy as np

        start = self.ev.A.data.qpos[:2].copy()
        axis = np.array([math.cos(reference), math.sin(reference)])
        side = np.array([-axis[1], axis[0]])
        schedule = np.stack((pulse, self.zero))
        estimates = []
        for hypothesis in self.models:
            with patch.object(self.ev.A, "model", hypothesis):
                cost, tilt = self.preview.evaluate(command, reference, schedule, self.horizon,
                                                   rate=rate, steady_rate=rate)
            offset = self.preview.data.qpos[:2] - start
            estimates.append(dict(cost=float(cost), tilt=float(tilt),
                                  advance=float(offset @ axis), lateral=float(offset @ side)))
        return estimates

    def save_state(self):
        from slope_preview import STATE

        runtime = self.ev.A
        self.ev.mujoco.mj_getState(runtime.model, runtime.data, self.preview.state, STATE)

    def proposals(self, command, reference, rate):
        safe = []
        for name, delta in self.options:
            estimates = self.assess(command, reference, rate, delta)
            if any(e["tilt"] > 52. or e["advance"] < .012 or abs(e["lateral"]) > .10 for e in estimates):
                continue
            rank = max(e["cost"] + .035 * max(0., e["tilt"] - 32.) for e in estimates)
            safe.append((rank, name, delta, estimates))
        return sorted(safe, key=lambda result: (result[0], result[1]))

    def screen(self, command, reference, rate):
        self.save_state()
        baseline = self.assess(command, reference, rate, self.zero)
        return baseline, self.proposals(command, reference, rate)

    def needs_recovery(self, baseline):
        return any(e["tilt"] >= 55. or e["advance"] < .010 for e in baseline)


def replay(ev, run, clocks):
    import numpy as np
    from slope_preview import BalancePreview

    folder = run / "precision"
    init_model(read(folder / "layout.json"), ev)
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    preview = BalancePreview(actor, SimpleNamespace())
    preview.initialize()
    controller = SupportRecovery(ev, preview)
    for clock in clocks:
        row, state, history = select_snapshot(folder, clock)
        restore(ev, actor, state, row[4], history, 1.)
        baseline, candidates = controller.screen(np.asarray(row[6:9], np.float32), row[3], row[5])
        print(json.dumps(dict(run=run.name, time_s=clock, xy=row[1:3].tolist(), contacts=list(map(float, ev.A.contacts())),
                              speed_m_s=row[6], cadence=row[5], baseline=baseline,
                              safe_count=len(candidates), best=[
                                  dict(name=name, residual=delta.tolist(), estimates=results)
                                  for _, name, delta, results in candidates[:3]
                              ]), allow_nan=False), flush=True)


def local_rollout(ev, run, clock, stop_x, seconds):
    import numpy as np
    from slope_preview import BalancePreview

    folder = run / "precision"
    init_model(read(folder / "layout.json"), ev)
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    preview = BalancePreview(actor, SimpleNamespace())
    preview.initialize()
    controller = SupportRecovery(ev, preview)
    row, state, history = select_snapshot(folder, clock)
    command = np.asarray(row[6:9], np.float32)
    heading, rate = row[3], row[5]
    raw_infer = actor.infer
    for index, world in enumerate(controller.models):
        for enabled in (False, True):
            with patch.object(ev.A, "model", world):
                restore(ev, actor, state, row[4], history, 1.)
                events, peak, pulse = [], 0., controller.zero
                for tick in range(round(seconds / .02)):
                    if enabled and tick % controller.pulse_ticks == 0:
                        pulse = controller.zero
                        controller.save_state()
                        baseline = controller.assess(command, heading, rate, controller.zero)
                        if controller.needs_recovery(baseline):
                            options = controller.proposals(command, heading, rate)
                            if options:
                                _, name, pulse, estimates = options[0]
                                events.append(dict(t=float(ev.A.data.time), name=name,
                                                   baseline=baseline, estimates=estimates))
                    with patch.object(actor, "infer", lambda obs: np.clip(raw_infer(obs) + pulse, -1., 1.)):
                        tilt, failed = native_tick(ev, actor, command, heading, rate)
                    peak = max(peak, tilt)
                    if failed or ev.A.data.qpos[0] >= stop_x:
                        break
                print(json.dumps(dict(run=run.name, source_clock=clock, condition=(1., .9)[index],
                                      residual=enabled, peak_deg=peak, failed=failed, end_x=float(ev.A.data.qpos[0]),
                                      target_x=stop_x, crossed=bool(not failed and ev.A.data.qpos[0] >= stop_x),
                                      seconds=(tick+1)*.02, events=events), allow_nan=False), flush=True)


def release_comparison(ev, run, clock, stop_x, centerline_y, seconds):
    import numpy as np
    from slope_preview import BalancePreview

    folder = run / "precision"
    init_model(read(folder / "layout.json"), ev)
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    preview = BalancePreview(actor, SimpleNamespace())
    preview.initialize()
    models = SupportRecovery(ev, preview).models
    row, state, history = select_snapshot(folder, clock)
    for hold_heading, hold_rate in ((False, False), (True, False), (False, True), (True, True)):
        for friction, model in zip((1., .9), models):
            with patch.object(ev.A, "model", model):
                restore(ev, actor, state, row[4], history, 1.)
                heading, peak = float(row[3]), 0.
                for tick in range(round(seconds / .02)):
                    if not hold_heading:
                        y = float(ev.A.data.qpos[1])
                        desired = math.atan2(centerline_y-y, .35)
                        heading += float(np.clip(desired-heading, -.012, .012))
                    tilt, failed = native_tick(ev, actor, row[6:9], heading, row[5] if hold_rate else 1.)
                    peak = max(peak, tilt)
                    if failed or ev.A.data.qpos[0] >= stop_x:
                        break
                print(json.dumps(dict(run=run.name, source_clock=clock, hold_heading=hold_heading, hold_rate=hold_rate,
                                      friction=friction, failed=failed, target_x=stop_x, end_x=float(ev.A.data.qpos[0]),
                                      cleared=bool(not failed and ev.A.data.qpos[0] >= stop_x),
                                      peak_deg=peak, seconds=(tick+1)*.02), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "assets", "classroom", "run"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--clocks", type=float, nargs="+", required=True)
    parser.add_argument("--stop-x", type=float)
    parser.add_argument("--centerline-y", type=float, help="Compare the heading and cadence handover separately")
    parser.add_argument("--seconds", type=float, default=7.)
    args = parser.parse_args()
    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev

    if args.stop_x is None:
        replay(ev, args.run, args.clocks)
    else:
        for clock in args.clocks:
            if args.centerline_y is None:
                local_rollout(ev, args.run, clock, args.stop_x, args.seconds)
            else:
                release_comparison(ev, args.run, clock, args.stop_x, args.centerline_y, args.seconds)


if __name__ == "__main__":
    main()
