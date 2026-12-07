"""Pinned V103 gait runtime. Route recovery is NOT encoded by these weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "pc-wifi-teleop-v5" / "kit"
sys.path.insert(0, str(KIT / "deployment/scripts"))
MODEL = HERE / "model/policy.onnx"
PINS = {"policy.onnx": "22f4e227f8c2bed69e18ab01fa5c62cfd65961739b179c2373eed00327cfae1c",
        "reference.npz": "e20d7bd9a8bd9138dfe5e51e6c8d0e60b44d4dd08c57fa6a8e4e773dce058eb7",
        "policy.json": "d97a6b5f055a998e5b4fb4e2f20dc8704c4d3a9f9a1e38228dbe0b7c46988d46"}

def verify():
    for name, expected in PINS.items():
        if hashlib.sha256((MODEL.parent/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"V103 artifact mismatch: {name}; no fallback")
    return PINS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for mode in ("check","link-check","enable-motors","shadow"):
        g.add_argument("--"+mode,action="store_true")
    p.add_argument("--max-seconds",type=int,default=30)
    p.add_argument("--pitch-trim",action="store_true",help="No-motor sensor shadow only")
    args=p.parse_args()
    if args.pitch_trim and not args.shadow:p.error("--pitch-trim requires --shadow")
    verify()
    if not 1 <= args.max_seconds <= 1800: p.error("invalid duration")
    if args.enable_motors:
        p.error("Motors locked in this candidate; complex-course teleop has not passed.")
    if args.shadow:
        import shadow
        return shadow.main(args.max_seconds,pitch_trim=args.pitch_trim)
    if args.link_check:
        import time
        from cues import ProfileKeys
        k=ProfileKeys((.025,.020,.025,.20),1,False)
        start=time.monotonic(); previous=None; last_msg=0.
        try:
            while time.monotonic()-start < args.max_seconds:
                k.get_last_command()
                now=time.monotonic()
                if k.raw_name!=previous or now-last_msg>=.25:
                    print('@LINK '+json.dumps(dict(received=k.raw_name,profile=k.lease.profile,mapped=k.intent.motion,
                        servo_position_writes=0,**k.link_metrics(now))),flush=True)
                    previous,last_msg=k.raw_name,now
                time.sleep(.015)
        finally: k.stop()
        return
    import field_pilot as fp
    sys.argv=[sys.argv[0],"--policy",str(MODEL),"--max-seconds",str(args.max_seconds),
              "--check"]
    print("V103 gait actor",PINS["reference.npz"],"ONNX",PINS["policy.onnx"],flush=True)
    fp.main()

if __name__ == "__main__":
    main()
