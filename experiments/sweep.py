# -*- coding: utf-8 -*-
import sys
try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import geopredict_mini as gp

configs = []
for nt in [120, 200, 300]:
    for gw in [0.05, 0.1, 0.2]:
        configs.append((nt, gw))

print("scanning (N_TRAIN, GEO_W, NOISE=0.2, EPOCHS=60, 2 seeds) ...")
for nt, gw in configs:
    gp.N_TRAIN = nt; gp.N_TEST = 120; gp.GEO_W = gw; gp.NOISE = 0.2; gp.EPOCHS = 60
    b, o = [], []
    for s in [0, 1]:
        r = gp.train_one(s)
        b.append(r['base_all']); o.append(r['ours_all'])
    bm, om = np.mean(b), np.mean(o)
    flag = "Ours WIN " if om < bm else "ours lose"
    print(f"N_TRAIN={nt:3d} GEO_W={gw:<4} | base {bm:.4f} | ours {om:.4f} | gap {(bm-om)*1000:+.2f}e-3 | {flag}")
