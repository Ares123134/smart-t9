"""Train & calibrate `chooser.mlp` (38 -> 64 -> 32 -> 1) and `lookback.mlp` (45 -> 64 -> 32 -> 1)
directly on exact Rust-extracted feature vectors (zero train/serve skew!).

Exports compact `ST9P` v1 binaries ready for `smart-t9-cli pack-v3`.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_feat_bin(path: Path, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Format: magic(4)='ST9F', ver(u32)=1, dim(u32), count(u32), then per row: f32[dim], u8 label, u8 group."""
    raw = path.read_bytes()
    magic, ver, fdim, count = struct.unpack_from("<4s3I", raw, 0)
    assert magic == b"ST9F" and ver == 1 and fdim == dim, (magic, ver, fdim, dim)
    row_sz = dim * 4 + 2
    assert len(raw) == 16 + count * row_sz, (len(raw), 16 + count * row_sz)
    dt = np.dtype([("x", np.float32, (dim,)), ("y", np.uint8), ("grp", np.uint8)])
    arr = np.frombuffer(raw, dtype=dt, offset=16, count=count)
    return arr["x"].copy(), arr["y"].astype(np.float32).copy(), arr["grp"].copy()


class TinyMlp(nn.Module):
    def __init__(self, in_dim: int, h1: int = 64, h2: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.fc1(x))
        z = F.silu(self.fc2(z))
        return self.fc3(z).squeeze(-1)


def export_st9p(model: TinyMlp, mean: np.ndarray, inv_std: np.ndarray, threshold: float, path: Path) -> int:
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    in_dim = mean.shape[0]
    h1 = sd["fc1.weight"].shape[0]
    h2 = sd["fc2.weight"].shape[0]
    buf = bytearray()
    buf += struct.pack("<4s4If", b"ST9P", 1, in_dim, h1, h2, float(threshold))
    buf += mean.astype(np.float32).tobytes()
    buf += inv_std.astype(np.float32).tobytes()
    buf += sd["fc1.weight"].astype(np.float32).tobytes()
    buf += sd["fc1.bias"].astype(np.float32).tobytes()
    buf += sd["fc2.weight"].astype(np.float32).tobytes()
    buf += sd["fc2.bias"].astype(np.float32).tobytes()
    buf += sd["fc3.weight"].astype(np.float32).tobytes()
    buf += sd["fc3.bias"].astype(np.float32).tobytes()
    path.write_bytes(buf)
    return len(buf)


def train_one(name: str, train_bin: Path, dim: int, out_path: Path, fp_weight: float, max_fp_rate: float, epochs: int = 35, h1: int = 96, h2: int = 48):
    X, y, grp = load_feat_bin(train_bin, dim)
    print(f"[{name}] loaded {len(y)} rows | pos={int(y.sum())} neg={int((y==0).sum())}", flush=True)

    # Bit 0 of grp: 0=train, 1=dev. Bit 1 of grp: 2=true clean-word negative (vs competing wrong cand on a typo!)
    is_dev = (grp & 1) == 1
    is_clean_neg = ((grp & 2) != 0) & (y < 0.5)
    tr_mask = ~is_dev
    dv_mask = is_dev
    if dv_mask.sum() < 100:
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(y))
        cut = int(len(y) * 0.85)
        tr_mask = np.zeros(len(y), dtype=bool); tr_mask[idx[:cut]] = True
        dv_mask = ~tr_mask

    X_tr, y_tr, cn_tr = X[tr_mask], y[tr_mask], is_clean_neg[tr_mask]
    X_dv, y_dv, cn_dv = X[dv_mask], y[dv_mask], is_clean_neg[dv_mask]
    print(f"[{name}] split train={len(y_tr)} (clean_neg={int(cn_tr.sum())}) | dev={len(y_dv)} (pos={int(y_dv.sum())}, clean_neg={int(cn_dv.sum())})", flush=True)

    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-4)
    inv_std = 1.0 / std

    X_tr_n = np.clip((X_tr - mean) * inv_std, -10.0, 10.0)
    X_dv_n = np.clip((X_dv - mean) * inv_std, -10.0, 10.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyMlp(dim, h1, h2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tx = torch.from_numpy(X_tr_n).to(device)
    ty = torch.from_numpy(y_tr).to(device)
    tcn = torch.from_numpy(cn_tr).to(device)
    dx = torch.from_numpy(X_dv_n).to(device)

    B = 2048
    # Only TRUE clean-word negatives get heavy `fp_weight`; competing wrong candidates on typo words
    # get weight 1.0 so they rank below the true fix WITHOUT crushing overall typo recall!
    if cn_tr.sum() >= 50:
        weights_per_row = torch.where(tcn, torch.full_like(ty, fp_weight), torch.ones_like(ty))
    else:
        weights_per_row = torch.where(ty > 0.5, torch.ones_like(ty), torch.full_like(ty, fp_weight))

    best_auc_proxy = -1.0
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tx), device=device)
        for s in range(0, len(tx), B):
            ii = perm[s:s + B]
            logits = model(tx[ii])
            loss_raw = F.binary_cross_entropy_with_logits(logits, ty[ii], reduction="none")
            loss = (loss_raw * weights_per_row[ii]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                dl = model(dx).cpu().numpy()
            pos_l = dl[y_dv == 1]
            neg_l = dl[cn_dv] if cn_dv.sum() >= 50 else dl[y_dv == 0]
            best_f = (0.0, 0.0, 0.0, 0.0)
            for th in np.linspace(-2.5, 4.5, 71):
                tp = (pos_l >= th).sum()
                fp = (neg_l >= th).sum()
                fn = len(pos_l) - tp
                prec = tp / max(tp + fp, 1)
                rec = tp / max(tp + fn, 1)
                f05 = 1.25 * prec * rec / max(0.25 * prec + rec, 1e-9)
                if f05 > best_f[0]:
                    best_f = (f05, th, prec, rec)
            if best_f[0] > best_auc_proxy:
                best_auc_proxy = best_f[0]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  ep {ep:2d}: dev F0.5={best_f[0]:.4f} th={best_f[1]:.2f} P={best_f[2]:.3f} R={best_f[3]:.3f} clean_fp={int((neg_l>=best_f[1]).sum())}/{len(neg_l)}", flush=True)

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        dl = model(dx).cpu().numpy()
    pos_l = dl[y_dv == 1]
    neg_l = dl[cn_dv] if cn_dv.sum() >= 50 else dl[y_dv == 0]

    # Calibrate threshold directly against clean-word negatives (or maximize F0.5)
    chosen_th = 0.0
    best_rec = -1.0
    if max_fp_rate <= 0.0:
        best_f05 = -1.0
        for th in np.linspace(-2.0, 4.5, 261):
            tp = (pos_l >= th).sum()
            fp = (neg_l >= th).sum()
            fn = len(pos_l) - tp
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f05 = 1.25 * prec * rec / max(0.25 * prec + rec, 1e-9)
            if f05 > best_f05:
                best_f05 = f05
                best_rec = float(rec)
                chosen_th = float(th)
    else:
        for th in np.linspace(-2.0, 6.0, 321):
            fp_r = (neg_l >= th).mean()
            if fp_r <= max_fp_rate:
                rec = (pos_l >= th).mean()
                if rec > best_rec:
                    best_rec = float(rec)
                    chosen_th = float(th)
    fp_final = float((neg_l >= chosen_th).mean())
    prec_final = float((pos_l >= chosen_th).sum() / max((pos_l >= chosen_th).sum() + (neg_l >= chosen_th).sum(), 1))
    print(f"[{name}] calibrated th={chosen_th:.3f} | dev R={best_rec:.3f} P={prec_final:.3f} clean_neg_FP={fp_final*100:.3f}%", flush=True)

    nb = export_st9p(model, mean, inv_std, chosen_th, out_path)
    print(f"[{name}] exported {out_path} ({nb} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp-weight", type=float, default=3.5)
    ap.add_argument("--max-fp-rate", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--h1", type=int, default=96)
    ap.add_argument("--h2", type=int, default=48)
    args = ap.parse_args()
    train_one(args.name, Path(args.data), args.dim, Path(args.out), args.fp_weight, args.max_fp_rate, args.epochs, args.h1, args.h2)


if __name__ == "__main__":
    main()
