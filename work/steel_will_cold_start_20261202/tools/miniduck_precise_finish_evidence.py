"""Live-state continuity check with the 2 cm finish gate enabled."""

import hashlib
from unittest.mock import patch


def evidence_trial(original_trial, prior_walls):
    import numpy as np
    import evaluate as ev
    import slope10_finish_celebration as victory
    from steel_will_fullcourse_audit import summarize_navigation
    original_dance=victory.celebrate
    original_step=victory.physics_step
    original_case=ev.run_case

    def wrapper(layout,graph,barriers,targets,model,seed,horizon,progress_file=None):
        nav={}; before={}; frames=[]; times=[]; controls=[]; tilts=[]; calls=[]
        goal=np.asarray(layout["goal_xy"])
        state_type=ev.mujoco.mjtState.mjSTATE_INTEGRATION
        def capture(data):
            state=np.empty(ev.mujoco.mj_stateSize(model,state_type))
            ev.mujoco.mj_getState(model,data,state,state_type)
            return dict(t=float(data.time),q=data.qpos.copy(),v=data.qvel.copy(),ctrl=data.ctrl.copy(),
                        state=state,data=data,model=ev.A.model)
        def observe_navigation(*args,**kwargs):
            observed=kwargs["physical_observer"]
            def record(frame):
                observed(frame)
                if np.linalg.norm(frame["data"].qpos[:2]-goal)<.12:
                    nav.update(capture(frame["data"]))
                    nav["mission_t"]=frame["t"]
            kwargs["physical_observer"]=record
            return original_case(*args,**kwargs)
        def monitored_step(target):
            if not frames:
                before.update(capture(ev.A.data))
                if not(nav and before["data"] is nav["data"] and before["model"] is nav["model"] and
                       np.array_equal(before["state"],nav["state"])):
                    raise RuntimeError("Native integration state changed between navigation and first dance step")
            res=original_step(target)
            if ev.A.data is not before["data"]:raise RuntimeError("Unexpected data replacement")
            frames.append(ev.A.data.qpos.copy());times.append(float(ev.A.data.time))
            controls.append(ev.A.data.ctrl.copy());tilts.append(float(res[1]))
            return res
        def counted_dance(*args,**kwargs):
            if calls:raise RuntimeError("Duplicate dance attempt")
            calls.append(1)
            with patch.object(victory,"physics_step",monitored_step):
                return original_dance(*args,**kwargs)
        with patch.object(ev,"run_case",observe_navigation),patch.object(victory,"celebrate",counted_dance):
            row,trace=original_trial(layout,graph,barriers,targets,model,seed,horizon,progress_file)
        audit=summarize_navigation(layout,barriers,prior_walls,row,trace["path"])
        original={k:row.get(k) for k in ("strict_navigation","strict_run_passed","obstacle_decisions_confirmed","celebration")}
        inside_terminal=bool(nav and abs(nav["mission_t"]-row["seconds"])<.001)
        gates=dict(memory_route=audit["memory_assisted_route_completed"],crossed=audit["crossed_finish"],
                   reported_goal=row["goal_reached"],no_fall_or_hit=not row["fell"] and not row["collision"],
                   final_xy_error_under_5cm=row["final_error_m"]<=.05,
                   final_yaw_within_3deg=abs(row["finish_yaw_error_deg"])<=3.,stable_3s=row["strict_settle_s"]>=3.,
                   current_decisions_consistent=audit["obstacle_events_consistent"],
                   required_slope_coverage=bool(audit["required_slopes"]) and audit["required_slopes"]==audit["supported_slopes"],
                   required_pit_coverage=bool(audit["required_pits"]) and audit["required_pits"]==audit["supported_pits"],
                   physical_final_navigation_frame=inside_terminal,
                   precision_finish=bool(row.get("precision_finish", {}).get("allowed")))
        dance=None; mode="ineligible"
        if calls:
            dance=row.get("celebration");mode="reused_original_celebration"
        elif all(gates.values()):
            actor=ev.RebuiltHeadingPolicy.load(str(ev.BASE),str(ev.CONTRACT))
            info=dict(path=trace["path"][:,1:3],seconds=row["seconds"],strict_nav_success=True)
            dance=counted_dance(actor,info,lambda q,tilt: None,amplitude=1.7,goal=tuple(goal),
                                  finish_line_x=layout["finish_line_x"],exit_y_bounds=(goal[1]-.13,goal[1]+.13),sample_dt=.04)
            mode="memory_navigation_only"
        cont=None
        if frames:
            ts=np.array(times);increments=np.diff(np.r_[before["t"],ts])
            def hash_state(x): return hashlib.sha256(x["state"].tobytes()).hexdigest()
            cont=dict(same_live_mjdata=nav["data"] is before["data"],same_live_model=nav["model"] is before["model"],
                      nav_integration_sha256=hash_state(nav),first_step_input_integration_sha256=hash_state(before),
                      nav_physics_time_s=nav["t"],pre_dance_physics_time_s=before["t"],end_physics_time_s=times[-1],
                      physics_samples=len(ts),max_interval_error_s=float(abs(increments-.02).max()),
                      elapsed_s=float(ts[-1]-before["t"]),clock_contiguous=bool(abs(increments-.02).max()<1e-6))
            trace["memory_nav_final_state"]=nav["state"];trace["memory_pre_dance_state"]=before["state"]
            trace["memory_dance_t"]=ts;trace["memory_dance_qpos"]=np.asarray(frames)
            trace["memory_dance_ctrl"]=np.asarray(controls);trace["memory_dance_tilt_deg"]=np.asarray(tilts)
        verified=bool(all(gates.values()) and dance and dance["pass"] and dance["dance_ticks"]==500 and
                      dance["post_dance_hold_s"]>=2. and cont and cont["clock_contiguous"] and len(calls)==1)
        row["independent_memory_finish"]=dict(gates=gates,mode=mode,original_gate=original,
                 navigation=audit,native_celebration_calls=len(calls),dance=dance,continuity=cont,passed=verified)
        return row,trace
    return wrapper
