"""Check that a point cloud gets the same PTv3 output alone and in a mixed batch, for both backends.

Training batches many samples and inference sends one, so nothing about a sample may depend on its batch mates.
Uses a small randomly initialised model and synthetic clouds; needs a GPU but no weights or data.

Run with: pixi run python scripts/check_batch_consistency.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from pointact.model.vla_pointact.action_head_3d.ptv3_backbone import get_ptv3_model_cls

VOXEL = 0.01
CTX_DIM = 32
CHANNELS = (48, 96)  # utonia's 3D RoPE needs head dims divisible by 3
TOL = 1e-4  # relative; rounding gives about 1e-6, a batch-dependent hilbert order about 1e-3


def make_cloud(shift, side):
    """1500 points in distinct voxels of a side^3 grid, translated by shift metres; includes the corner voxel."""
    cells = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(side**3 - 1)[:1499]])
    ijk = torch.stack([cells // side**2, cells // side % side, cells % side], 1).float()
    ijk[1:] += 0.3  # keep points off the voxel borders
    return torch.cat([ijk * VOXEL + shift, torch.rand(len(ijk), 3)], 1)


def run(model, clouds, ctx, action):
    n = len(clouds)
    lens = torch.tensor([len(c) for c in clouds], device="cuda")
    feat = torch.cat(clouds).cuda()
    out = model(
        {
            "coord": feat[:, :3],
            "grid_size": VOXEL,
            "offset": lens.cumsum(0),
            "feat": feat,
            "context": ctx.repeat(n, 1),
            "context_offset": torch.arange(1, n + 1, device="cuda") * len(ctx),
            "action_feat": action.repeat(n, 1, 1),
        }
    )
    first = out.batch == 0
    return out.grid_coord[first], out.feat[first], out.action_feat[0]


def rel_diff(a, b):
    return ((a - b).norm() / a.norm()).item()


@torch.no_grad()
def check(backend):
    torch.manual_seed(0)
    model = get_ptv3_model_cls(backend, with_action=True)(
        in_channels=6,
        stride=(2,),
        enc_depths=(4, 2),  # block i uses serialization order i, so 4 blocks cover z and hilbert
        enc_channels=CHANNELS,
        enc_num_head=(2, 4),
        enc_patch_size=(128, 128),
        ctx_channels=CTX_DIM,
        drop_path=0.0,
        enc_mode=True,
        apply_point_ca=False,
    )
    model = model.cuda().eval()
    for module in model.modules():  # the serialization order is shuffled at inference too
        if hasattr(module, "shuffle_orders"):
            module.shuffle_orders = False
    ctx, action = torch.randn(4, CTX_DIM).cuda(), torch.randn(1, 1, CHANNELS[0]).cuda()

    cloud = make_cloud(0.0, side=30)
    # 2.4 voxels lower (as mug_rack place vs pick), and large enough to need one more serialization bit
    mate = make_cloud(-0.024, side=40)
    grid, feat, act = run(model, [cloud], ctx, action)
    grid_b, feat_b, act_b = run(model, [cloud, mate], ctx, action)

    same_grid = torch.equal(grid, grid_b)
    diffs = (rel_diff(feat, feat_b), rel_diff(act, act_b)) if same_grid else (float("nan"),) * 2
    ok = same_grid and max(diffs) < TOL
    print(
        f"[{'ok' if ok else 'FAIL'}] {backend}: same grid {same_grid}, "
        f"relative diff point features {diffs[0]:.1e}, action features {diffs[1]:.1e}"
    )
    return ok


if __name__ == "__main__":
    results = [check(backend) for backend in ("concerto", "utonia")]
    sys.exit(0 if all(results) else 1)
