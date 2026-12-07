"""Check a slower final approach with the existing physical finish gate."""

from dataclasses import replace
from unittest.mock import patch

from miniduck_next_wave import read
import run_b2_exit_guard
import run_transition


def main(run=run_b2_exit_guard.main):
    install = run_transition.add_transition_control

    def with_finish_pacing(nav, ev, nodes, args, expected, evidence):
        import numpy as np

        install(nav, ev, nodes, args, expected, evidence)
        line = read(args.out / "input/layout.json")["finish_line_x"]
        nominal = nav.command
        captured = False
        backup_hold = False

        def command(pose, clock, hits=None):
            nonlocal captured, backup_hold
            in_finish = list(nav.path) == ["J10", "finish"] and nav.return_to is None
            after_line = pose[0] - line
            if in_finish and not captured and after_line >= -.36:
                data, model = ev.A.data, ev.A.model
                state_type = ev.mujoco.mjtState.mjSTATE_INTEGRATION
                state = np.empty(ev.mujoco.mj_stateSize(model, state_type))
                ev.mujoco.mj_getState(model, data, state, state_type)
                np.savez_compressed(args.out / "finish_approach_start.npz", state=state,
                                    phase=nav.actor.phase, actions=nav.actor.actions,
                                    walk_heading=np.nan if nav.walk_heading is None else nav.walk_heading,
                                    forward_command=nav.forward_command)
                captured = True
            target = nominal(pose, clock, hits)
            if not in_finish or after_line < -.36 or nav.phase == "settle":
                return target
            if backup_hold or after_line >= .020:
                if not backup_hold:
                    nav.event("finish_pacing_backup_hold", clock, pose, line_depth_m=after_line)
                backup_hold = True
                return ev.brake()
            if target.vx <= 0. or abs(target.yaw_rate) > .005:
                return target
            cap = float(np.interp(-after_line, (.08, .36), (.028, .070)))
            if target.vx <= cap:
                return target
            if "finish_pace_entry" not in evidence:
                evidence["finish_pace_entry"] = {"time_s": clock, "xy": list(pose[:2]), "cap_m_s": cap}
                nav.event("finish_pace_limited", clock, pose, cap_m_s=cap)
            nav.forward_command = min(nav.forward_command, cap)
            return replace(target, vx=cap)

        nav.command = command
        return nav

    with patch.object(run_transition, "add_transition_control", with_finish_pacing):
        run()


if __name__ == "__main__":
    main()
