# -*- coding: utf-8 -*-
"""
GeoPredict-mini —— 极简可复现实验（方向2）

核心命题：
  预测式 3D Gaussian 几何（深度）作为【训练时】监督，能提升一个操作关键点轨迹预测器的精度；
  推理时丢弃几何分支，只保留轻量轨迹头（对应论文 "inference requires only lightweight query tokens"）。

公平性设计（针对旧 main1.py 的"水分"逐一修复）：
  1) 两模型输入完全相同：只吃 [RGB 观测 + 历史关键点]。
  2) 推理结构完全相同：ours 的几何分支仅训练时存在，推理丢弃。
  3) 统一、不带权重的评测指标：3D 轨迹 L1 误差（世界坐标），不用加权 loss 直接比。
  4) 训练/测试严格隔离 + 固定随机种子 + 多种子均值±标准差。
  5) 场景用 3D Gaussian 表示并 splat 渲染；深度监督来自 3DGS 渲染的 GT 深度（非自证）。
"""
import os, json, random, time, sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- 超参 ----------
H = W = 64
FOCAL = 64.0
CX = CY = 32.0
BG_DEPTH = 3.0
DEPTH_LO = 16
T = 8
K = 3
N_TRAIN = 200
N_TEST = 120
EPOCHS = 100
BATCH = 64
LR = 1e-3
GEO_W = 0.2
GTOKEN = 32
NOISE = 0.15
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
VERBOSE = True

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# ---------- 场景与 3DGS 渲染 ----------
def fibonacci_sphere(n, r):
    pts = []
    ga = np.pi * (3 - np.sqrt(5))
    for i in range(n):
        y = 1 - (i / (n - 1)) * 2
        rad = np.sqrt(1 - y * y)
        th = ga * i
        pts.append([np.cos(th) * rad, y, np.sin(th) * rad])
    return np.array(pts) * r

def make_scene(rng):
    occluded = rng.random() < 0.5
    cx = rng.uniform(-0.5, 0.5); cy = rng.uniform(-0.4, 0.4); cz = rng.uniform(1.4, 2.2)
    r = 0.18
    tp = fibonacci_sphere(18, r) + np.array([cx, cy, cz])
    tcolor = np.array([1.0, 0.2, 0.2])
    tscale = 0.10
    P = [tp]; C = [np.tile(tcolor, (tp.shape[0], 1))]; S = [np.full(tp.shape[0], tscale)]
    if occluded:
        # 实心遮挡块：盖住目标中心，逼模型做"几何补全"才能定位抓取点
        bx = cx + rng.uniform(-0.04, 0.04); by = cy + rng.uniform(-0.04, 0.04); bz = cz - 0.30
        g = np.linspace(-0.13, 0.13, 6)
        gx, gy = np.meshgrid(g, g)
        bp = np.stack([gx.ravel() + bx, gy.ravel() + by, np.full(36, bz)], 1)
        bcolor = np.array([0.2, 0.4, 1.0])
        P.append(bp); C.append(np.tile(bcolor, (bp.shape[0], 1))); S.append(np.full(bp.shape[0], 0.07))
    P = np.concatenate(P, 0).astype(np.float32)
    C = np.concatenate(C, 0).astype(np.float32)
    S = np.concatenate(S, 0).astype(np.float32)
    grasp = np.array([cx, cy, cz - r - 0.05], dtype=np.float32)
    return P, C, S, grasp, occluded

def render_np(P, C, S):
    x = P[:, 0]; y = P[:, 1]; z = np.maximum(P[:, 2], 0.3)
    u = CX + FOCAL * x / z
    v = CY - FOCAL * y / z
    sigma = np.maximum(S * FOCAL / z, 0.6)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    du = u[:, None, None] - xx[None]
    dv = v[:, None, None] - yy[None]
    w = np.exp(-0.5 * (du ** 2 + dv ** 2) / (sigma[:, None, None] ** 2))
    denom = w.sum(0) + 1e-8
    rgb = (w[:, :, :, None] * C[:, None, None, :]).sum(0) / denom[:, :, None]
    depth = (w * z[:, None, None]).sum(0) / denom
    bg = denom < 1e-3
    rgb[bg] = 0.25
    depth[bg] = BG_DEPTH
    return rgb.astype(np.float32), depth.astype(np.float32)

def make_trajectory(rng, grasp):
    start = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), 1.0], dtype=np.float32)
    mid = (start + grasp) / 2
    d = grasp - start
    n = np.cross(d, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(n) < 1e-6:
        n = np.cross(d, np.array([1.0, 0.0, 0.0]))
    n = n / (np.linalg.norm(n) + 1e-8)
    ctrl = mid + n * rng.uniform(0.15, 0.35)
    ts = np.linspace(0, 1, T)
    traj = np.stack([(1 - t) ** 2 * start + 2 * (1 - t) * t * ctrl + t ** 2 * grasp for t in ts]).astype(np.float32)
    return traj

def gen_dataset(n, rng):
    out = []
    for _ in range(n):
        P, C, S, grasp, occ = make_scene(rng)
        rgb_clean, depth = render_np(P, C, S)
        rgb = np.clip(rgb_clean + rng.normal(0, NOISE, rgb_clean.shape), 0, 1)
        traj = make_trajectory(rng, grasp)
        depth16 = depth.reshape(DEPTH_LO, H // DEPTH_LO, DEPTH_LO, W // DEPTH_LO).mean((1, 3))
        out.append(dict(rgb=rgb.transpose(2, 0, 1).astype(np.float32),
                        depth16=depth16.astype(np.float32),
                        traj=traj, occ=occ, P=P, C=C, S=S, grasp=grasp))
    return out

# ---------- 模型 ----------
class Model(nn.Module):
    def __init__(self, geo_sup):
        super().__init__()
        self.geo_sup = geo_sup
        self.obs = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.obs_fc = nn.Linear(64, 64)
        self.hist_fc = nn.Sequential(nn.Linear(K * 3, 64), nn.ReLU(), nn.Linear(64, 64))
        # 几何 token 分支：h -> g（两个模型都有，推理时都只算到这里）
        self.token = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, GTOKEN))
        # 轨迹头：吃 [h, g]
        self.traj = nn.Sequential(nn.Linear(128 + GTOKEN, 128), nn.ReLU(), nn.Linear(128, (T - K) * 3))
        # 深度解码器：只在 Ours 训练时存在，把 g 解码成深度图（监督后反向迫使 g 编码几何）
        if geo_sup:
            self.depth_dec = nn.Sequential(nn.Linear(GTOKEN, 64), nn.ReLU(), nn.Linear(64, DEPTH_LO * DEPTH_LO))
    def forward(self, rgb, hist, with_geo=False):
        h = torch.cat([self.obs_fc(self.obs(rgb).flatten(1)), self.hist_fc(hist.flatten(1))], 1)
        g = self.token(h)
        pred = self.traj(torch.cat([h, g], 1)).view(-1, T - K, 3)
        if self.geo_sup and with_geo:
            dep = torch.sigmoid(self.depth_dec(g)).view(-1, 1, DEPTH_LO, DEPTH_LO) * BG_DEPTH
            return pred, dep
        return pred

# ---------- 训练 + 评测（单种子） ----------
def train_one(seed):
    seed_all(seed)
    rng = np.random.RandomState(seed)
    tr = gen_dataset(N_TRAIN, rng)
    te = gen_dataset(N_TEST, rng)

    def to_t(ds):
        rgb = torch.tensor(np.stack([d['rgb'] for d in ds]))
        depth16 = torch.tensor(np.stack([d['depth16'] for d in ds])).unsqueeze(1)
        traj = torch.tensor(np.stack([d['traj'] for d in ds]))
        hist = traj[:, :K]
        future = traj[:, K:]
        occ = torch.tensor([d['occ'] for d in ds], dtype=torch.bool)
        return rgb, depth16, hist, future, occ

    rgb_tr, dep_tr, hist_tr, fut_tr, _ = to_t(tr)
    rgb_te, dep_te, hist_te, fut_te, occ_te = to_t(te)

    base = Model(False).to(device)
    ours = Model(True).to(device)
    opt_base = torch.optim.Adam(base.parameters(), LR)
    opt_ours = torch.optim.Adam(ours.parameters(), LR)

    hist_traj = []  # (base_traj_loss, ours_traj_loss) per epoch —— 只记录不带权的轨迹 loss
    n_batch = (N_TRAIN + BATCH - 1) // BATCH
    t0 = time.time()
    for ep in range(EPOCHS):
        base.train(); ours.train()
        idx = torch.randperm(N_TRAIN)
        lb = 0.0; lo = 0.0
        for b in range(0, N_TRAIN, BATCH):
            bi = idx[b:b + BATCH]
            rgb = rgb_tr[bi].to(device); hist = hist_tr[bi].to(device)
            fut = fut_tr[bi].to(device); dep = dep_tr[bi].to(device)

            pred_b = base(rgb, hist)
            loss_b = F.l1_loss(pred_b, fut)
            opt_base.zero_grad(); loss_b.backward(); opt_base.step()

            pred_o, dep_o = ours(rgb, hist, with_geo=True)
            loss_traj_o = F.l1_loss(pred_o, fut)
            loss_o = loss_traj_o + GEO_W * F.l1_loss(dep_o, dep)
            opt_ours.zero_grad(); loss_o.backward(); opt_ours.step()

            lb += loss_b.item(); lo += loss_traj_o.item()
        hist_traj.append((lb / n_batch, lo / n_batch))
        if VERBOSE and (ep + 1) % 20 == 0:
            print(f"  [seed {seed}] epoch {ep+1}/{EPOCHS} | trajL1 base={lb/n_batch:.4f} ours={lo/n_batch:.4f} ({time.time()-t0:.0f}s)")

    base.eval(); ours.eval()
    with torch.no_grad():
        def err(model):
            preds = []
            for b in range(0, N_TEST, BATCH):
                rgb = rgb_te[b:b + BATCH].to(device); hist = hist_te[b:b + BATCH].to(device)
                preds.append(model(rgb, hist).cpu())
            pred = torch.cat(preds, 0)
            e = (pred - fut_te).abs().mean(dim=(1, 2))
            e_final = (pred[:, -1] - fut_te[:, -1]).abs().mean(dim=1)
            return e, e_final, pred
        eb, eb_f, _ = err(base)
        eo, eo_f, _ = err(ours)
        # 验证几何分支确实学会了 3DGS 渲染的深度
        dep_errs = []
        for b in range(0, N_TEST, BATCH):
            rgb = rgb_te[b:b + BATCH].to(device); hist = hist_te[b:b + BATCH].to(device)
            _, dep_o = ours(rgb, hist, with_geo=True)
            dep_errs.append((dep_o.cpu() - dep_te[b:b + BATCH]).abs().mean(dim=(1, 2, 3)))
        ours_depth_err = torch.cat(dep_errs, 0).mean().item()

    return dict(seed=seed, hist=hist_traj, ours_depth_err=ours_depth_err,
                base_all=eb.mean().item(), ours_all=eo.mean().item(),
                base_final=eb_f.mean().item(), ours_final=eo_f.mean().item(),
                base_occ=eb[occ_te].mean().item(), ours_occ=eo[occ_te].mean().item(),
                base_clr=eb[~occ_te].mean().item(), ours_clr=eo[~occ_te].mean().item(),
                base=base, ours=ours, te=te, rgb_te=rgb_te, hist_te=hist_te, fut_te=fut_te)

# ---------- 可视化 ----------
def visualize(res):
    base, ours = res['base'].cpu(), res['ours'].cpu()
    te = res['te']
    # 选一个遮挡（几何密集）样本
    occ_idx = [i for i, d in enumerate(te) if d['occ']]
    si = occ_idx[0] if occ_idx else 0
    d = te[si]
    rgb_in = d['rgb']  # (3,H,W) 含噪
    P, C, S = d['P'], d['C'], d['S']
    rgb_clean, depth_gt = render_np(P, C, S)
    traj_gt = d['traj']

    with torch.no_grad():
        rgb_t = torch.tensor(rgb_in).unsqueeze(0); hist_t = torch.tensor(traj_gt[:K]).unsqueeze(0)
        pred_b = base(rgb_t, hist_t).squeeze(0).numpy()
        pred_o, dep_o = ours(rgb_t, hist_t, with_geo=True)
        pred_o = pred_o.squeeze(0).numpy(); dep_o = dep_o.squeeze().numpy()

    full_b = np.concatenate([traj_gt[:K], pred_b], 0)
    full_o = np.concatenate([traj_gt[:K], pred_o], 0)

    # 图1：深度渲染（3DGS）对比
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ax[0].imshow(rgb_clean); ax[0].set_title('3DGS RGB Render (clean)'); ax[0].axis('off')
    im1 = ax[1].imshow(depth_gt, cmap='viridis'); ax[1].set_title('3DGS GT Depth'); ax[1].axis('off'); fig.colorbar(im1, ax=ax[1], fraction=0.046)
    im2 = ax[2].imshow(dep_o, cmap='viridis'); ax[2].set_title('Ours Predicted Depth'); ax[2].axis('off'); fig.colorbar(im2, ax=ax[2], fraction=0.046)
    plt.tight_layout(); plt.savefig('fig_depth_3dgs.png', dpi=130); plt.close(fig)

    # 图2：轨迹可视化（3D）
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(111, projection='3d')
    ax.plot(traj_gt[:, 0], traj_gt[:, 1], traj_gt[:, 2], 'k-o', lw=2, ms=5, label='GT trajectory')
    ax.plot(full_b[:, 0], full_b[:, 1], full_b[:, 2], 's--', color='gray', lw=2, label='Baseline pred')
    ax.plot(full_o[:, 0], full_o[:, 1], full_o[:, 2], '^-', color='red', lw=2, label='Ours pred')
    ax.scatter(*d['grasp'], c='green', s=120, marker='*', label='Grasp target')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z'); ax.legend(); ax.set_title('Trajectory prediction (occluded scene)')
    plt.tight_layout(); plt.savefig('fig_traj_3d.png', dpi=130); plt.close(fig)
    print('  [viz] saved fig_depth_3dgs.png, fig_traj_3d.png (sample idx', si, ')')

# ---------- 主流程 ----------
def main():
    print('device =', device)
    results = []
    for s in SEEDS:
        print(f'== train seed {s} ==')
        results.append(train_one(s))
    last = results[-1]

    def agg(key):
        vals = [r[key] for r in results]
        return float(np.mean(vals)), float(np.std(vals))

    print('\n================ 公平评测（多种子均值±std） ================')
    rows = [
        ('Test 轨迹 L1 误差 (all)', 'base_all', 'ours_all'),
        ('Test 终点/抓取点 L1 误差', 'base_final', 'ours_final'),
        ('遮挡子集 轨迹 L1 误差', 'base_occ', 'ours_occ'),
        ('无遮挡子集 轨迹 L1 误差', 'base_clr', 'ours_clr'),
    ]
    table = []
    for name, bk, ok in rows:
        bm, bs = agg(bk); om, os_ = agg(ok)
        rel = (bm - om) / (bm + 1e-9) * 100
        table.append(dict(metric=name, baseline=f'{bm:.4f}±{bs:.4f}', ours=f'{om:.4f}±{os_:.4f}', rel_improve=f'{rel:.1f}%'))
        print(f'{name:28s} | Base {bm:.4f}±{bs:.4f} | Ours {om:.4f}±{os_:.4f} | 相对提升 {rel:.1f}%')
    dm, ds_ = agg('ours_depth_err')
    print(f'{"Ours 几何分支深度重建 L1 (仅训练)":28s} | {dm:.4f}±{ds_:.4f}  (说明 3DGS 深度监督被有效学到)')
    json.dump(dict(rows=table, ours_depth_err=f'{dm:.4f}±{ds_:.4f}'), open('metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('\n[metrics.json saved]')

    # loss 曲线（用最后一个种子，只画不带权轨迹 loss）
    h = last['hist']
    h = np.array(h)
    plt.figure(figsize=(6.5, 4))
    plt.plot(range(1, len(h) + 1), h[:, 0], 'gray', ls='--', label='Baseline (traj L1)')
    plt.plot(range(1, len(h) + 1), h[:, 1], 'red', lw=2, label='Ours (traj L1, same metric)')
    plt.xlabel('Epoch'); plt.ylabel('Trajectory L1 loss (train)'); plt.title('Training loss (same unweighted metric)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig('fig_loss.png', dpi=130); plt.close()
    print('[saved fig_loss.png]')

    # 柱状图：all / occ / clear
    names = ['All', 'Occluded', 'Clear']
    b_ = [agg('base_all')[0], agg('base_occ')[0], agg('base_clr')[0]]
    o_ = [agg('ours_all')[0], agg('ours_occ')[0], agg('ours_clr')[0]]
    x = np.arange(len(names)); w = 0.35
    plt.figure(figsize=(6.5, 4))
    plt.bar(x - w/2, b_, w, label='Baseline', color='gray')
    plt.bar(x + w/2, o_, w, label='Ours', color='red')
    for xi, bv, ov in zip(x, b_, o_):
        plt.text(xi - w/2, bv, f'{bv:.3f}', ha='center', va='bottom', fontsize=8)
        plt.text(xi + w/2, ov, f'{ov:.3f}', ha='center', va='bottom', fontsize=8)
    plt.xticks(x, names); plt.ylabel('Trajectory L1 error (test)'); plt.title('Test error by scene type'); plt.legend(); plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout(); plt.savefig('fig_bar.png', dpi=130); plt.close()
    print('[saved fig_bar.png]')

    visualize(last)
    print('\nDONE.')

if __name__ == '__main__':
    main()
