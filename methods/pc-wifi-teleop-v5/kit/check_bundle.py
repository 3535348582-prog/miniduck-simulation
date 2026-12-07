"""Verify all distributed files. Offline; no GPIO."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
rows=(root/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()
for row in rows:
    digest,name=row.split('  ',1)
    path=(root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise SystemExit('MISMATCH: '+name)
print('OK:',len(rows),'files')
