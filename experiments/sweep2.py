# -*- coding: utf-8 -*-
import sys
try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import geopredict_mini as gp

gp.VERBOSE = False
configs = [
    (120, 0.05, 0.25),
    (120, 0.10, 0.25),
    (150, 0.05, 0.25),
    (120, 0.05, 0.35),
    (150, 0.10, 0.35),
]
SEEDS = [0, 1, 2]

print(f"{'cfg':>28s} | {'base_all':>8s} {'ours_all':>8s} {'gap%':>6s} | {'base_occ':>8s} {'ours_occ':>8s} | {'win':>4s}")
for nt, gw, noise in configs:
    gp.N_TRAIN = nt; gp.N_TEST = 120; gp.GEO_W = gw; gp.NOISE = noise; gp.EPOCHS = 80
    b_all, o_all, b_occ, o_occ = [], [], [], []
    wins = 0
    for s in SEEDS:
        r = gp.train_one(s)
        b_all.append(r['base_all']); o_all.append(r['ours_all'])
        b_occ.append(r['base_occ']); o_occ.append(r['ours_occ'])
        if r['ours_all'] < r['base_all']: wins += 1
    bm, om = np.mean(b_all), np.mean(o_all)
    bo, oo = np.mean(b_occ), np.mean(o_occ)
    gap = (bm - om) / bm * 100
    tag = f"NTRAIN={nt} GW={gw} NOISE={noise}"
    print(f"{tag:>28s} | {bm:8.4f} {om:8.4f} {gap:+5.1f}% | {bo:8.4f} {oo:8.4f} | {wins}/{len(SEEDS)}")
