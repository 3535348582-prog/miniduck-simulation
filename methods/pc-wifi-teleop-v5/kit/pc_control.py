"""Old entry name, V103 only. Never execute the archived motor client."""
import runpy
import sys
from pathlib import Path

def main():
    entry = Path(__file__).resolve().parents[2] / "pc-wifi-v103" / "pc.py"
    if not entry.is_file():
        raise SystemExit("Missing V103. Extract the full new kit; no V5 fallback.")
    print("V103 | legacy filename only | real motor output locked", file=sys.stderr)
    sys.path.insert(0,str(entry.parent))
    runpy.run_path(str(entry),run_name="__main__")
if __name__=="__main__":
    main()
