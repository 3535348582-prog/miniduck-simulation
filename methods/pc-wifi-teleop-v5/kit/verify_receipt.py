"""Summarize the evidence without turning a link test into a robot success claim."""
import json
from pathlib import Path
from collections import defaultdict
def main():
    d=Path(__file__).resolve().parent/'evidence'
    for filename,count in [('hold60_v4',9),('hold60_v5',9),('hold120_fresh_v4',18),
                           ('hold120_fresh_v5',18),('hold120_confirmation_v4',27),('hold120_confirmation_v5',27)]:
        rows=[json.loads(line) for line in (d/(filename+'.jsonl')).read_text(encoding='utf8').splitlines()]
        if len(rows)!=count or len(set((r['name'],r['roll'],r['friction']) for r in rows))!=count:
            raise ValueError(filename+' incomplete or duplicated')
        groups=defaultdict(list)
        for r in rows:groups[r['name']].append(r['passed'])
        print(filename, ' '.join(f"{k}={sum(v)}/{len(v)}" for k,v in groups.items()))
if __name__=='__main__':main()
