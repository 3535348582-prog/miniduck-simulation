"""Prepare a verified V103 gait warm start. No robot connection. No default training."""
import argparse
import functools
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHOD = HERE.parent
ARCHIVE = HERE / "native-000000122880.zip"
COURSE_SHA = "3a720747b7a25bea3884fcda99bbe95568353b457fb51e6bb7cba4d83c2c8389"
PINS = {
    ARCHIVE: "504c9494c14da1a653d051417355f82e83b36a0ea3b395014155d7e8b9abca7d",
    METHOD / "model/reference.npz": "e20d7bd9a8bd9138dfe5e51e6c8d0e60b44d4dd08c57fa6a8e4e773dce058eb7",
    METHOD / "model/policy.onnx": "22f4e227f8c2bed69e18ab01fa5c62cfd65961739b179c2373eed00327cfae1c",
    METHOD / "model/policy.json": "d97a6b5f055a998e5b4fb4e2f20dc8704c4d3a9f9a1e38228dbe0b7c46988d46",
}
ROUTE_PINS = {
    "recipe-v103.json": "4f5b00779105198e617bd7dd63a926b952f88412706566f5cc2f25653647d8a9",
    "controllers/run_wave_v103_selective_recovery.py": "acc2629c21f757a434c68a4d063c404c20d63b5f3d638b9f4a8c0b53c63e289a",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files():
    for path, expected in PINS.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Wrong V103 asset: {path.name}")
    relative = Path("work/steel_will_support_20261204")
    roots = [METHOD.parents[1] / relative,
             METHOD.parent / "pc-wifi-teleop-v5/kit/simulation_reference" / relative]
    available = [r for r in roots if r.is_dir()]
    require(available, "Missing V103 route files; use the branch checkout, not the teleop ZIP")
    for root in available:
        for name, expected in ROUTE_PINS.items():
            require(hashlib.sha256((root/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected,
                    f"Wrong V103 route: {root/name}")


def prepare(output, *, course_archive=None):
    verify_files()
    out = Path(output).resolve()
    if course_archive is not None:
        require(hashlib.sha256(course_archive.read_bytes()).hexdigest() == COURSE_SHA,
                "Wrong classroom release; use the original miniducktraining_classroom.tar.gz, not a research checkout")
    out.mkdir(parents=True, exist_ok=False)
    if course_archive is not None:
        with tarfile.open(course_archive, "r:gz") as bundle:
            bundle.extractall(out/"classroom", filter="data")
        root = out/"classroom/miniducktraining_classroom"
        sys.path[:0] = [str(root/p) for p in ("vendor", "training", "tools")]
    import jax
    import jax.numpy as jnp
    import numpy as np
    import onnxruntime as ort
    import tensorstore as ts
    from brax.training import types
    from brax.training.acme import running_statistics as rs
    from brax.training.agents.ppo import networks

    native = out / "000000122880"
    with zipfile.ZipFile(ARCHIVE) as z:
        z.extractall(native)  # archive bytes were pinned before extraction
    store = {"driver": "ocdbt", "base": {"driver": "file", "path": native.as_posix() + "/"}}

    def read(key):
        v = np.asarray(ts.open({"driver": "zarr", "kvstore": store, "path": key}, open=True)
                       .result().read().result())
        require(np.isfinite(v).all(), f"Non-finite native tensor: {key}")
        return v

    cfg = json.loads((native/"ppo_network_config.json").read_text())
    require(cfg["observation_size"] == {"state": [75], "privileged_state": [175]}
            and cfg["action_size"] == 10 and cfg["normalize_observations"] is True, "Wrong PPO interface")
    spec = dict(cfg["network_factory_kwargs"])
    require(spec["activation"] == "silu" and all(spec[k] == "lecun_uniform" for k in
            ("policy_network_kernel_init_fn", "value_network_kernel_init_fn")), "Unexpected architecture")
    spec.update(activation=jax.nn.silu, policy_network_kernel_init_fn=jax.nn.initializers.lecun_uniform,
                value_network_kernel_init_fn=jax.nn.initializers.lecun_uniform)
    factory = functools.partial(networks.make_ppo_networks, **spec)
    norm = rs.RunningStatisticsState(
        count=types.UInt64(hi=jnp.asarray(read("0.count.hi")), lo=jnp.asarray(read("0.count.lo"))),
        std_eps=jnp.asarray(read("0.std_eps")),
        **{k: {o: jnp.asarray(read(f"0.{k}.{o}")) for o in cfg["observation_size"]}
           for k in ("mean", "std", "summed_variance")})

    def network(prefix, dims):
        layers = {}
        for i, (din, dout) in enumerate(zip(dims, dims[1:])):
            layer = {k: jnp.asarray(read(f"{prefix}.params.hidden_{i}.{k}")) for k in ("kernel", "bias")}
            require(layer["kernel"].shape == (din, dout) and layer["bias"].shape == (dout,), "Layer shape mismatch")
            layers[f"hidden_{i}"] = layer
        return {"params": layers}

    actor = network(1, (75, 512, 256, 128, 20))
    value = network(2, (175, 512, 256, 128, 1))
    deployed = {"mean": norm.mean["state"], "std": norm.std["state"]}
    for i in range(4):
        deployed[f"w{i}"] = actor["params"][f"hidden_{i}"]["kernel"]
        deployed[f"b{i}"] = actor["params"][f"hidden_{i}"]["bias"]
    with np.load(METHOD/"model/reference.npz", allow_pickle=False) as ref:
        require(set(deployed) == set(ref.files) and all(np.array_equal(ref[k], v) for k, v in deployed.items()),
                "Native actor or normalization differs from deployed V103")
    rng = np.random.default_rng(103)
    obs = {k: np.asarray(norm.mean[k]) + np.asarray(norm.std[k]) * rng.standard_normal((64, *shape), dtype=np.float32)
           for k, shape in cfg["observation_size"].items()}
    net = factory({k: tuple(s) for k,s in cfg["observation_size"].items()}, 10, preprocess_observations_fn=rs.normalize)
    logits = net.policy_network.apply(norm, actor, obs)
    actions = np.asarray(net.parametric_action_distribution.mode(logits))
    values = np.asarray(net.value_network.apply(norm, value, obs))
    require(values.size == 64 and np.isfinite(values).all(), "Bad critic output")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    onnx = ort.InferenceSession(str(METHOD/"model/policy.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    other = np.stack([onnx.run(None, {onnx.get_inputs()[0].name: row[None]})[0].reshape(10) for row in obs["state"]])
    delta = float(np.max(np.abs(actions - other)))
    require(actions.shape == (64,10) and delta <= 1e-5, f"ONNX parity error {delta}")
    report = dict(parent="V103", parent_native_step=122880, training_kind="warm_start",
                  optimizer_restored=False, rng_restored=False, new_optimizer_updates=0,
                  assets_sha256={p.name: h for p,h in PINS.items()}, route_text_sha256=ROUTE_PINS,
                  exact_deployment_tensors=len(deployed), critic_finite_rows=int(values.size),
                  action_probe_rows=64, act_max_abs_error=delta, hardware_tested=False)
    (out/"start.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, allow_nan=False), flush=True)
    return (norm, actor, value), factory


def run_probe(params, factory, classroom, out, seed):
    """One bounded simulation-only update; no in-place promotion or old optimizer."""
    root = Path(classroom).resolve(strict=True)
    require(Path(sys.path[0]).resolve() == root/"vendor", "Expected the pinned classroom vendor tree")
    from brax.training.agents.ppo import train, checkpoint
    from classroom_environment import ClassroomEnv, classroom_randomize
    from curriculum_reset.wrapping import wrap_consistent
    from stability_contact import contact_physics
    from checkpoint_compatibility import safe_config
    env = ClassroomEnv()
    eval_env = ClassroomEnv(evaluation=True)
    require(int(env.action_size) == 10, "Environment action size mismatch")
    config = safe_config(checkpoint.network_config(env.observation_size, env.action_size, True, factory))
    require(config["observation_size"] == {"state":[75],"privileged_state":[175]} or
            {k:list(v) for k,v in config["observation_size"].items()} == {"state":[75],"privileged_state":[175]},
            "Environment observation size mismatch")
    root_out = Path(out).resolve()
    import numpy as np
    def retain(steps, _, current):
        if steps:
            import jax
            require(all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(current)), "Nonfinite checkpoint")
            checkpoint.save(root_out/"candidates", int(steps), current, config)
    with contact_physics(env):
        _, trained, _ = train.train(environment=env, eval_env=eval_env, network_factory=factory,
                    normalize_observations=True, restore_params=params, restore_value_fn=True,
                    wrap_env_fn=wrap_consistent, randomization_fn=classroom_randomize,
                    seed=seed, num_envs=32, num_eval_envs=2, episode_length=40, unroll_length=40,
                    num_timesteps=1280, batch_size=8, num_minibatches=4, num_updates_per_batch=1,
                    num_evals=1, learning_rate=2e-6, policy_params_fn=retain)
    moved = any(not np.array_equal(np.asarray(trained[1]["params"][k]["kernel"]), np.asarray(v["kernel"]))
                for k,v in params[1]["params"].items())
    require(moved and any((root_out/"candidates").glob("[0-9]*")), "No verified candidate update")
    (root_out/"candidate.json").write_text(json.dumps(dict(parent="V103", seed=seed,
         planned_transitions=1280, actor_changed=True, promoted=False))+"\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="New directory; refuses to overwrite")
    ap.add_argument("--train-probe", type=Path, metavar="ORIGINAL_CLASSROOM_TAR_GZ",
                    help="Opt in to a bounded PPO run; requires the pinned course archive and Linux environment")
    ap.add_argument("--seed", type=int, default=103)
    args = ap.parse_args()
    params, factory = prepare(args.out, course_archive=args.train_probe)
    if args.train_probe:
        run_probe(params, factory, args.out/"classroom/miniducktraining_classroom", args.out, args.seed)


if __name__ == "__main__":
    main()
