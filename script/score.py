"""Batch RAVEN inference on a SMILES CSV; retain every input row."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import config as c
from models.oracle import RavenOracle, SCORE_COLUMNS
from utils.common import configure_runtime


def main():
    device = configure_runtime(c.DEVICE, c.CPU_THREADS)
    frame = pd.read_csv(c.INPUT_CSV)
    col = next(col for col in frame.columns if col.strip().lower() == 'smiles')
    oracle = RavenOracle(device)
    scores = oracle.score(frame[col].fillna('').astype(str).tolist())
    for i, name in enumerate(SCORE_COLUMNS):
        frame[name] = [s[i] if s is not None else None for s in scores]
    frame['score_status'] = ['ok' if s is not None else 'invalid_or_multicomponent' for s in scores]
    c.SCORE_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(c.SCORE_CSV, index=False, encoding='utf-8-sig')
    print(f'Saved {len(frame)} rows to {c.SCORE_CSV}')


if __name__ == '__main__':
    main()
