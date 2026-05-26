#!/usr/bin/env python3
"""
EquiPoseV2 parameter & FLOPs statistics: equivariant vs invariant layers.

Usage:
  cd /home/xjt/experiment/equpose
  python scripts/count_params.py
  python scripts/count_params.py --all
  python scripts/count_params.py --pt_dim 256 --pt_layers 4 --pt_heads 4
"""

import sys
import os
import argparse

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import numpy as np
from equpose import EquiPoseV2
from equpose.config import vtr_encoder


EQUIVARIANT_CLASSES = {
    'VNLinear', 'VNMaxPool', 'VNBatchNorm', 'VNLeakyReLU',
    'VNLinearLeakyReLU', 'VNLinearAndLeakyReLU',
}


def _classify_param(param_name, model):
    parts = param_name.rsplit('.', 1)
    mod_path = parts[0] if len(parts) > 1 else ''
    if not mod_path:
        return 'eq' if type(model).__name__ in EQUIVARIANT_CLASSES else 'inv'

    segments = mod_path.split('.')
    try:
        mod = model
        for seg in segments:
            if seg.isdigit():
                mod = mod[int(seg)]
            else:
                mod = getattr(mod, seg)
            if type(mod).__name__ in EQUIVARIANT_CLASSES:
                return 'eq'
    except (AttributeError, TypeError, IndexError):
        pass
    return 'inv'


def _bar(value, max_value, width=30):
    if max_value == 0:
        return ''
    filled = int(value / max_value * width)
    return '█' * filled + '░' * (width - filled)


def _section(title):
    print(f"\n{'─' * 78}")
    print(f"  {title}")
    print(f"{'─' * 78}")


def _print_overview(eq_total, inv_total, total):
    eq_pct = eq_total / total * 100 if total else 0
    inv_pct = inv_total / total * 100 if total else 0

    print()
    print(f"  {'Total params:':20s} {total:>12,}")
    print()
    print(f"  Equivariant  {_bar(eq_total, total, 50)}  {eq_total:>10,}  ({eq_pct:5.1f}%)")
    print(f"               VNLinear / VNMaxPool / VNBatchNorm / VNLeakyReLU")
    print()
    print(f"  Invariant    {_bar(inv_total, total, 50)}  {inv_total:>10,}  ({inv_pct:5.1f}%)")
    print(f"               Linear / Conv1d / LayerNorm / BatchNorm1d")
    print()


def _print_module_table(groups):
    print(f"  {'Module':<28s} {'Equiv':>10s} {'Inv':>10s} {'Total':>10s}")
    print(f"  {'─' * 76}")

    for prefix, label, eq_sum, inv_sum, expected in groups:
        tot = eq_sum + inv_sum
        if tot == 0:
            continue
        bar_w = 25
        eq_w = int(eq_sum / tot * bar_w) if tot > 0 else 0
        inv_w = bar_w - eq_w
        bar_str = '█' * eq_w + '▓' * inv_w
        print(f"  {label:<28s} {eq_sum:>10,} {inv_sum:>10,} {tot:>10,}  {bar_str}")


def _print_block_internal(eq_params, inv_params, block_name, prefix, items):
    print(f"\n  {block_name} internals:")
    print(f"  {'Sub-module':<52s} {'Params':>10s} {'Type':>6s}")
    print(f"  {'─' * 78}")

    totals = []
    for label, cat, match_key in items:
        cat_dict = eq_params if cat == 'eq' else inv_params
        s = 0
        for key_pattern in match_key.split('|'):
            s += sum(v for k, v in cat_dict.items()
                     if k.startswith(prefix) and key_pattern in k)
        if s > 0:
            totals.append((label, s, cat))

    max_s = max(s for _, s, _ in totals) if totals else 1
    for label, s, cat in totals:
        bar = _bar(s, max_s, 20)
        tag = 'equiv' if cat == 'eq' else 'inv'
        print(f"  {label:<52s} {s:>10,}  [{tag}]  {bar}")


def estimate_flops(model, B=1, N=196):
    flops = 0
    stage_flops = {}

    encoder_flops = 0
    encoder_flops += 2 * B * 2 * 64 * 3 * N * 24
    encoder_flops += 2 * B * 128 * 128 * 3 * N * 16
    encoder_flops += 2 * B * 256 * 256 * 3 * N * 8
    encoder_flops += 2 * B * 512 * 512 * 3 * N * 4
    encoder_flops += 2 * B * 960 * 1024 * 3 * N
    encoder_flops += 2 * B * 1024 * 1024 * 3 * N
    encoder_flops += 2 * B * 2048 * 512 * 3
    encoder_flops += 2 * B * 512 * 512 * 3
    encoder_flops += 2 * B * 512 * 256 * 3
    stage_flops['1. VTR Encoder'] = encoder_flops
    flops += encoder_flops

    gram_flops = 0
    gram_flops += 2 * B * 1024 * 16 * 3 * N
    gram_flops += 2 * B * 16 * 16 * 3 * N
    gram_flops += 2 * B * 256 * 256 * N
    stage_flops['2. Gram Extractor'] = gram_flops
    flops += gram_flops

    pt_layers = len(model.pt_blocks)
    if pt_layers == 0:
        pt_dim = 256; pt_heads = 4; head_dim = 64; K = 16; rpe_hidden = 64
    else:
        pt_dim = model.pt_blocks[0].dim
        pt_heads = model.pt_blocks[0].num_heads
        head_dim = pt_dim // pt_heads
        K = model.pt_blocks[0].num_neighbors
        rpe_hidden = model.pt_blocks[0].rpe_mlp[0].out_features

    pt_flops = 0
    pt_flops += 2 * B * 258 * pt_dim * N
    pt_flops += 2 * B * pt_dim * pt_dim * N

    for i in range(pt_layers):
        pt_flops += 2 * B * N * pt_dim * pt_dim
        pt_flops += 2 * B * N * K * pt_dim * pt_dim
        pt_flops += 2 * B * N * K * pt_dim * pt_dim
        pt_flops += 2 * B * N * pt_dim * pt_dim
        pt_flops += 2 * B * N * K * 1 * rpe_hidden
        pt_flops += 2 * B * N * K * rpe_hidden * pt_heads
        pt_flops += 2 * B * N * K * pt_dim
        pt_flops += 2 * B * N * K * pt_dim
        pt_flops += 2 * B * N * pt_dim * 4 * pt_dim
        pt_flops += 2 * B * N * 4 * pt_dim * pt_dim

    pt_flops += B * pt_dim * N * 2
    stage_flops['3. Point Transformer'] = pt_flops
    flops += pt_flops

    pool_dim = pt_dim * 2
    vg = model.v_global_dim
    dpk_flops = 0

    for _ in range(3):
        dpk_flops += 2 * B * pool_dim * 512
        dpk_flops += 2 * B * 512 * 512
        dpk_flops += 2 * B * 512 * 17 * vg

    dpk_flops += 3 * 2 * B * 17 * vg * 3
    dpk_flops += 2 * B * 17 * 3
    dpk_flops += 2 * B * 17 * 3
    dpk_flops += 2 * B * 17 * 3 * 2
    dpk_flops += 2 * B * vg * 128 * 3
    dpk_flops += 2 * B * 128 * 128 * 3
    dpk_flops += 2 * B * 128 * 17 * 3

    stage_flops['4. DPK + VN Res.'] = dpk_flops
    flops += dpk_flops

    return flops, stage_flops


def _format_flops(f):
    if f >= 1e9:
        return f"{f/1e9:.2f} G"
    elif f >= 1e6:
        return f"{f/1e6:.2f} M"
    elif f >= 1e3:
        return f"{f/1e3:.2f} K"
    return f"{f:.0f}"


def count_params_and_flops(model, model_name, B=1, N=196, verbose=False):
    total = 0
    eq_params = {}
    inv_params = {}
    eq_detail = []
    inv_detail = []

    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        cat = _classify_param(name, model)
        if cat == 'eq':
            eq_params[name] = n
            eq_detail.append((name, n))
        else:
            inv_params[name] = n
            inv_detail.append((name, n))

    eq_total = sum(eq_params.values())
    inv_total = sum(inv_params.values())

    print()
    print("╔" + "═" * 76 + "╗")
    print(f"║  {model_name}  Params & FLOPs" + " " * (60 - len(model_name)) + "║")
    print("╚" + "═" * 76 + "╝")

    _print_overview(eq_total, inv_total, total)

    _section("Per-module param distribution  █ Equiv  ▓ Inv")
    groups = _build_groups(model, eq_params, inv_params)
    _print_module_table(groups)

    _section("VTR Encoder internals")
    _print_vtr_internal(eq_params, inv_params)

    _section("Point Transformer Block internals")
    _print_ptblock_internal(eq_params, inv_params)

    _section("Theoretical FLOPs (B=1, N=196)")
    total_flops, stage_flops = estimate_flops(model, B=B, N=N)
    max_f = max(stage_flops.values()) if stage_flops else 1
    for stage_name in stage_flops:
        f = stage_flops[stage_name]
        pct = f / total_flops * 100 if total_flops else 0
        bar = _bar(f, max_f, 35)
        print(f"  {stage_name:<25s} {_format_flops(f):>10s}  ({pct:5.1f}%)  {bar}")
    print(f"  {'─' * 60}")
    print(f"  {'Total':25s} {_format_flops(total_flops):>10s}")
    print(f"  (KNN distance, LayerNorm, softmax not counted; actual ~ +10%)")

    print()
    print("  " + "═" * 73)
    eq_pct = eq_total / total * 100 if total else 0
    inv_pct = inv_total / total * 100 if total else 0
    print(f"  Equiv params {eq_total:>10,} ({eq_pct:5.1f}%)  "
          f"{_bar(eq_total, total, 40)}")
    print(f"  Inv params   {inv_total:>10,} ({inv_pct:5.1f}%)  "
          f"{_bar(inv_total, total, 40)}")
    print(f"  Total params {total:>10,}")
    print(f"  Total FLOPs  {_format_flops(total_flops):>10s}  (B=1, N=196)")
    print("  " + "═" * 73)

    if verbose:
        _section("Equivariant params detail")
        for name, n in sorted(eq_detail, key=lambda x: -x[1]):
            print(f"  {name:<65s} {n:>10,}")
        _section("Invariant params detail")
        for name, n in sorted(inv_detail, key=lambda x: -x[1]):
            print(f"  {name:<65s} {n:>10,}")

    return eq_total, inv_total, total, total_flops


def _build_groups(model, eq_params, inv_params):
    groups = [
        ('encoder.grouper_l', 'VTR Group Layers (KNN)', 'eq'),
        ('encoder.vn_1.',     'VTR VN Block 1 (2->64)', 'eq'),
        ('encoder.vn_2.',     'VTR VN Block 2 (128->128)', 'eq'),
        ('encoder.vn_3.',     'VTR VN Block 3 (256->256)', 'eq'),
        ('encoder.vn_4.',     'VTR VN Block 4 (512->512)', 'eq'),
        ('encoder.vn_5.',     'VTR Fusion (960->1024)', 'eq'),
        ('encoder.gl_maxpool', 'VTR Global VNMaxPool', 'eq'),
        ('encoder.vn_global_1', 'V_global Refine 1 (2048->512)', 'eq'),
        ('encoder.vn_global_2', 'V_global Refine 2 (512->vg)', 'eq'),
        ('gram_extractor.vn_proj', 'Gram Proj VNLinear(1024->16)', 'eq'),
        ('pt_embed.',         'PT Input Embed Conv1d', 'inv'),
    ]

    for i in range(len(model.pt_blocks)):
        blk_prefix = f'pt_blocks.{i}.'
        groups.append((blk_prefix, f'PT Block {i} (Self-Attn+FFN)', 'inv'))

    groups.append(('gram_extractor.pt_proj', 'Gram pt_proj (Conv1d+BN+GELU)', 'inv'))

    vg = model.v_global_dim
    groups.append(('mlp_q1.', f'DPK Q1 MLP (512->512->17*vg)', 'inv'))
    groups.append(('mlp_q2.', f'DPK Q2 MLP (512->512->17*vg)', 'inv'))
    groups.append(('mlp_k.',  f'DPK K  MLP (512->512->17*vg)', 'inv'))
    groups.append(('vn_residual.', f'VN Residual ({vg}->128->17)', 'eq'))

    result = []
    for prefix, label, expected in groups:
        eq_sum = sum(v for k, v in eq_params.items() if k.startswith(prefix))
        inv_sum = sum(v for k, v in inv_params.items() if k.startswith(prefix))
        result.append((prefix, label, eq_sum, inv_sum, expected))
    return result


def _print_vtr_internal(eq_params, inv_params):
    layers_config = [
        ('encoder.vn_1.', 'VN Block 1  [2->64]   (nsample=24)'),
        ('encoder.vn_2.', 'VN Block 2  [128->128] (nsample=16)'),
        ('encoder.vn_3.', 'VN Block 3  [256->256] (nsample=8)'),
        ('encoder.vn_4.', 'VN Block 4  [512->512] (nsample=4)'),
        ('encoder.vn_5.', 'Fusion      [960->1024]'),
    ]

    for prefix, lname in layers_config:
        eq_s = sum(v for k, v in eq_params.items() if k.startswith(prefix))
        if eq_s > 0:
            print(f"  {lname:<42s} {eq_s:>10,}  [all-equiv]")

    print()
    for prefix, lname in [
        ('encoder.vn_global_1', 'V_global Refine 1 [2048->512] (VNLinear+ReLU)'),
        ('encoder.vn_global_2', 'V_global Refine 2 [512->256]  (VNLinear)'),
    ]:
        eq_s = sum(v for k, v in eq_params.items() if k.startswith(prefix))
        print(f"  {lname:<52s} {eq_s:>10,}  [all-equiv]")


def _print_ptblock_internal(eq_params, inv_params):
    block_prefix = 'pt_blocks.0.'
    block_params = {}
    for k, v in inv_params.items():
        if k.startswith(block_prefix):
            short = k[len(block_prefix):]
            block_params[short] = v

    if not block_params:
        print("  (No PT blocks, pt_layers=0)")
        return

    items = [
        ('Q/K/V/Out Proj (Linear x4)', 'inv', 'q_proj|k_proj|v_proj|out_proj'),
        ('RPE MLP (Linear 1->64->H)',  'inv', 'rpe_mlp'),
        ('FFN (Linear C->4C->C)',      'inv', 'ffn'),
        ('LayerNorm x2',               'inv', 'norm'),
    ]

    _print_block_internal(eq_params, inv_params,
                          'InvariantPointTransformerBlock (x1)',
                          block_prefix, items)


def main():
    parser = argparse.ArgumentParser(description='EquiPoseV2 Params & FLOPs')
    parser.add_argument('--v_global_dim', type=int, default=256)
    parser.add_argument('--pt_dim', type=int, default=256)
    parser.add_argument('--pt_layers', type=int, default=4)
    parser.add_argument('--pt_heads', type=int, default=4)
    parser.add_argument('--pt_neighbors', type=int, default=16)
    parser.add_argument('--all', action='store_true', help='show per-param detail')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_points', type=int, default=196)
    args = parser.parse_args()

    if args.pt_dim % args.pt_heads != 0:
        print(f"[Error] pt_dim ({args.pt_dim}) must be divisible by pt_heads ({args.pt_heads})")
        sys.exit(1)

    model = EquiPoseV2(
        encoder_hypers=vtr_encoder,
        num_joints=17,
        v_global_dim=args.v_global_dim,
        pt_dim=args.pt_dim,
        pt_layers=args.pt_layers,
        pt_heads=args.pt_heads,
        pt_neighbors=args.pt_neighbors,
    )

    name = (f'EquiPoseV2  (D={args.pt_dim}, L={args.pt_layers}, '
            f'H={args.pt_heads}, Vg={args.v_global_dim})')

    count_params_and_flops(model, name, B=args.batch_size,
                           N=args.num_points, verbose=args.all)


if __name__ == '__main__':
    main()
