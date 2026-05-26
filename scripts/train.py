#!/usr/bin/env python3
"""
EquiPoseV2 training script.

Usage:
  cd /home/xjt/experiment/equpose
  python scripts/train.py --setting S1-P1 --epochs 200 --batch_size 32 --lr 1e-4
"""

import sys
import os
import logging
from datetime import datetime

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse

from equpose.metrics import mpjpe, p_mpjpe
from equpose.data import mRIPose
from equpose import EquiPoseV2
from equpose.config import vtr_encoder

_base_dir = _project_root


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description='EquiPoseV2 Training')

    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)

    parser.add_argument('--setting', type=str, default='S1-P1')

    parser.add_argument('--v_global_dim', type=int, default=256)
    parser.add_argument('--pt_dim', type=int, default=256)
    parser.add_argument('--pt_layers', type=int, default=4)
    parser.add_argument('--pt_heads', type=int, default=4)
    parser.add_argument('--pt_neighbors', type=int, default=16)

    parser.add_argument('--shrink_ratio', type=float, default=1.0)
    parser.add_argument('--early_stop_patience', type=int, default=20)
    parser.add_argument('--scheduler_patience', type=int, default=5)
    parser.add_argument('--scheduler_factor', type=float, default=0.5)

    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--data_dir', type=str, default='../dataset/mRI_data')
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--remark', type=str, default='')

    return parser.parse_args()


def main():
    args = parse_args()

    # ---- 1. Paths & logging ----
    data_dir = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(_base_dir, args.data_dir)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    if args.save_dir:
        save_dir = os.path.join(_base_dir, args.save_dir) if not os.path.isabs(args.save_dir) else args.save_dir
        log_dir = save_dir
        model_pth_dir = save_dir
        runs_dir = os.path.join(save_dir, 'runs')
    else:
        log_dir = os.path.join(_base_dir, 'log')
        model_pth_dir = os.path.join(_base_dir, 'model_pth')
        runs_dir = os.path.join(_base_dir, 'runs')
    for d in [log_dir, model_pth_dir, runs_dir]:
        os.makedirs(d, exist_ok=True)

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    log_file = os.path.join(log_dir, f'ev2_{timestamp}.log')
    model_save_path = os.path.join(model_pth_dir, f'best_ev2_{timestamp}.pth')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logging.info(f"EquiPoseV2 Training started")
    logging.info(f"  Setting:           {args.setting}")
    logging.info(f"  v_global_dim:      {args.v_global_dim}")
    logging.info(f"  pt_dim:            {args.pt_dim}")
    logging.info(f"  pt_layers:         {args.pt_layers}")
    logging.info(f"  pt_heads:          {args.pt_heads}")
    logging.info(f"  pt_neighbors:      {args.pt_neighbors}")
    logging.info(f"  Remark:            {args.remark}")
    logging.info(f"  Log:               {log_file}")
    logging.info(f"  Model save:        {model_save_path}")

    writer = SummaryWriter(log_dir=os.path.join(runs_dir, f'ev2_{timestamp}'))
    set_seed(args.seed)

    # ---- 2. Dataset ----
    setting_path = os.path.join(data_dir, args.setting)
    train_dataset = mRIPose(setting_path, '/train')
    test_dataset = mRIPose(setting_path, '/test')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)
    logging.info(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    # ---- 3. Model ----
    if args.pt_dim % args.pt_heads != 0:
        raise ValueError(f"pt_dim ({args.pt_dim}) must be divisible by pt_heads ({args.pt_heads})")

    model = EquiPoseV2(
        encoder_hypers=vtr_encoder,
        num_joints=17,
        v_global_dim=args.v_global_dim,
        pt_dim=args.pt_dim,
        pt_layers=args.pt_layers,
        pt_heads=args.pt_heads,
        pt_neighbors=args.pt_neighbors,
        extra_scalar_channels=2,
    ).cuda()

    n_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Parameters: {n_params:,}")

    # ---- 4. Optimizer + AMP ----
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.scheduler_factor,
        patience=args.scheduler_patience, verbose=True
    )
    scaler = torch.amp.GradScaler('cuda')

    # ---- 5. Resume ----
    start_epoch = 0
    best_mpjpe = float('inf')
    early_stop_counter = 0
    latest_path = os.path.join(model_pth_dir, 'latest_ev2_checkpoint.pth')

    if args.resume and args.save_dir and os.path.exists(latest_path):
        logging.info(f"[Resume] {latest_path}")
        ckpt = torch.load(latest_path, map_location='cuda')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt.get('scheduler_state_dict', scheduler.state_dict()))
        scaler.load_state_dict(ckpt.get('scaler_state_dict', scaler.state_dict()))
        start_epoch = ckpt['epoch'] + 1
        best_mpjpe = ckpt.get('best_mpjpe', float('inf'))
        early_stop_counter = ckpt.get('early_stop_counter', 0)
        scheduler.best = best_mpjpe
        logging.info(f"  Resume epoch {start_epoch}, best_mpjpe={best_mpjpe:.4f}")

    # ---- 6. Training loop ----
    pelvis_indices = [11, 12]

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss_list = []

        for data_dict in train_loader:
            points = data_dict['data'].cuda().float()
            gt_joints = data_dict['pose_label'].cuda().float()

            xyz = points[:, :, :3]
            extra = points[:, :, 3:]

            with torch.amp.autocast('cuda'):
                pred_joints = model(xyz, extra_feats=extra)

                label_pelvis = torch.mean(gt_joints[:, pelvis_indices, :], dim=1, keepdim=True)
                pred_pelvis = torch.mean(pred_joints[:, pelvis_indices, :], dim=1, keepdim=True)
                pred_aligned = pred_joints + (label_pelvis - pred_pelvis)

                loss = mpjpe(pred_aligned, gt_joints)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_list.append(loss.item())

        avg_train_loss = np.mean(train_loss_list)
        current_lr = optimizer.param_groups[0]['lr']
        logging.info(f"Epoch {epoch:3d} | Train Loss: {avg_train_loss:.6f} | LR: {current_lr:.2e}")
        writer.add_scalar('Train/Loss', avg_train_loss, epoch)
        writer.add_scalar('LR', current_lr, epoch)

        # ---- Test ----
        model.eval()
        test_mpjpe_list = []
        test_pa_list = []

        with torch.no_grad():
            for data_dict in test_loader:
                points = data_dict['data'].cuda().float()
                gt_joints = data_dict['pose_label'].cuda().float()

                xyz = points[:, :, :3]
                extra = points[:, :, 3:]
                pred_joints = model(xyz, extra_feats=extra)

                pred_pelvis = torch.mean(pred_joints[:, pelvis_indices, :], dim=1, keepdim=True)
                label_pelvis = torch.mean(gt_joints[:, pelvis_indices, :], dim=1, keepdim=True)
                pred_joints = pred_joints + (label_pelvis - pred_pelvis)

                if args.shrink_ratio != 1.0:
                    pred_pelvis2 = torch.mean(pred_joints[:, pelvis_indices, :], dim=1, keepdim=True)
                    pred_joints = pred_pelvis2 + (pred_joints - pred_pelvis2) / args.shrink_ratio

                test_mpjpe_list.append(mpjpe(pred_joints, gt_joints).item())
                test_pa_list.append(
                    p_mpjpe(pred_joints.cpu().numpy(), gt_joints.cpu().numpy()).item()
                )

        avg_mpjpe = np.mean(test_mpjpe_list)
        avg_pa = np.mean(test_pa_list)

        logging.info(f"Epoch {epoch:3d} | Test MPJPE: {avg_mpjpe:.4f} | "
                     f"PA-MPJPE: {avg_pa:.4f} | LR: {current_lr:.2e}")
        writer.add_scalar('Test/MPJPE', avg_mpjpe, epoch)
        writer.add_scalar('Test/PA-MPJPE', avg_pa, epoch)

        scheduler.step(avg_mpjpe)

        if avg_mpjpe < best_mpjpe:
            best_mpjpe = avg_mpjpe
            early_stop_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_mpjpe': best_mpjpe,
                'args': vars(args),
            }, model_save_path)
            logging.info(f"  => Best model saved (MPJPE: {best_mpjpe:.4f})")
        else:
            early_stop_counter += 1
            logging.info(f"  Early stop: {early_stop_counter}/{args.early_stop_patience}")

        if args.save_dir:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_mpjpe': best_mpjpe,
                'early_stop_counter': early_stop_counter,
                'args': vars(args),
            }, latest_path)

        if early_stop_counter >= args.early_stop_patience:
            logging.info(f"Early stopping triggered!")
            break

    writer.close()
    logging.info(f"Training done. Best MPJPE: {best_mpjpe:.4f}")


if __name__ == '__main__':
    main()
