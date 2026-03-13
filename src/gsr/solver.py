import torch, roma
import numpy as np
import copy

from src.gsr.renderer import render
from src.gsr.loss import get_loss_tracking
from src.gsr.overlap import compute_overlap_gaussians
from src.utils.pose_utils import update_pose


class CustomPipeline:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False

def viewpoint_localizer(viewpoint, gaussians, base_lr: float=1e-3):
    """Localize a single viewpoint in a 3DGS

    Args:
        viewpoint (Camera): Camera instance
        gaussians (Gaussians): 3D Gaussians to locate the viewpoint
        base_lr (float, optional). Defaults to 1e-3.

    Returns:
        _type_: _description_
    """
    opt_params = []
    pipe = CustomPipeline()
    bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda", requires_grad=False)
    config = {
        'Training': {
            'monocular': False,
            "rgb_boundary_threshold": 0.01,
        }
    }

    init_T = viewpoint.get_T.detach()
    
    opt_params.append(
        {
            "params": [viewpoint.cam_rot_delta],
            "lr": 3*base_lr,
            "name": "rot_{}".format(viewpoint.uid),
        }
    )
    opt_params.append(
        {
            "params": [viewpoint.cam_trans_delta],
            "lr": base_lr,
            "name": "trans_{}".format(viewpoint.uid),
        }
    )
    opt_params.append(
        {
            "params": [viewpoint.exposure_a],
            "lr": 0.01,
            "name": "exposure_a_{}".format(viewpoint.uid),
        }
    )
    opt_params.append(
        {
            "params": [viewpoint.exposure_b],
            "lr": 0.01,
            "name": "exposure_b_{}".format(viewpoint.uid),
        }
    )
    optimizer = torch.optim.Adam(opt_params)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.98, patience=5, verbose=False)
    
    loss_log = []
    opt_iterations = 100
    for tracking_itr in range(opt_iterations):
        optimizer.zero_grad()
        render_pkg = render(
            viewpoint, gaussians, pipe, bg_color
        )
        image, depth, opacity = (
            render_pkg["render"],
            render_pkg["depth"],
            render_pkg["opacity"],
        )
        
        loss = get_loss_tracking(config, image, depth, opacity, viewpoint)
        loss.backward()
        loss_log.append(loss.item())
        
        with torch.no_grad():
            optimizer.step()
            scheduler.step(loss)
            converged = update_pose(viewpoint)
        
        if converged:
            break
    
    rel_tsfm = (init_T.inverse() @ viewpoint.get_T).inverse()
    loss_residual = loss.item()
    
    return converged, rel_tsfm, loss_residual, loss_log

def gaussian_registration(src_dict, tgt_dict, config: dict, visualize=False):
    """_summary_

    Args:
        src_dict (dict): dictionary of source gaussians and its keyframes
        tgt_dict (dict): dictionary of target gaussians and its keyframes
        base_lr (float, optional): the base learning rate for optimization. Defaults to 5e-3.

    Returns:
        dict: dictionary of registration result
    """
    
    # print("Pairwise registration ...")
    min_overlap_ratio = float(config.get("min_overlap_ratio", 0.2))
    overlap_dist_threshold = float(config.get("overlap_dist_threshold", 0.03))
    init_overlap = compute_overlap_gaussians(src_dict['gaussians'], tgt_dict['gaussians'], overlap_dist_threshold)
    if init_overlap < min_overlap_ratio:
        print("Initial overlap between two submaps are too small, skipping ...")
        return {
            'successful': False,
            "pred_tsfm": torch.eye(4).cuda(),
            "gt_tsfm": torch.eye(4).cuda(),
            "overlap": float(init_overlap.item()),
            "residual_mean": float("nan"),
            "residual_std": float("nan"),
            "residual_min": float("nan"),
            "converged_ratio": 0.0,
            "loss_last_mean": float("nan"),
        }
    
    src_3dgs = copy.deepcopy(src_dict['gaussians'])
    tgt_3dgs = copy.deepcopy(tgt_dict['gaussians'])
    
    # compute gt tsfm
    src_keyframe= src_dict['cameras'][0].get_T.detach()
    src_gt= src_dict['cameras'][0].get_T_gt.detach()
    tgt_keyframe= tgt_dict['cameras'][0].get_T.detach()
    tgt_gt= tgt_dict['cameras'][0].get_T_gt.detach()
    delta_src = src_gt.inverse() @ src_keyframe
    delta_tgt = tgt_gt.inverse() @ tgt_keyframe
    gt_tsfm = delta_tgt.inverse() @ delta_src
    
    # similarity choosing
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src_desc, tgt_desc = src_dict['kf_desc'], tgt_dict['kf_desc']
    
    score_cross = torch.einsum("id,jd->ij", src_desc.to(device), tgt_desc.to(device))
    score_best_src = score_cross.max(dim=1).values
    score_best_tgt = score_cross.max(dim=0).values

    src_count = int(score_best_src.numel())
    tgt_count = int(score_best_tgt.numel())
    src_k = min(2, src_count)
    tgt_k = min(2, tgt_count)

    src_tie_break = torch.arange(src_count, device=device, dtype=score_best_src.dtype) * 1e-12
    tgt_tie_break = torch.arange(tgt_count, device=device, dtype=score_best_tgt.dtype) * 1e-12

    ii = torch.argsort(score_best_src - src_tie_break, descending=True)[:src_k]
    jj = torch.argsort(score_best_tgt - tgt_tie_break, descending=True)[:tgt_k]
    
    src_view_list = [copy.deepcopy(src_dict['cameras'][i.item()]) for i in ii]
    tgt_view_list = [copy.deepcopy(tgt_dict['cameras'][j.item()]) for j in jj]
    
    pred_list, residual_list, converged_list, loss_log_list = [], [], [], []
    
    pipe = CustomPipeline()
    bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda", requires_grad=False)
    # per-cam
    for viewpoint in src_view_list:
        
        # use rendered image as target not the raw observation
        if config["use_render"]:
            render_pkg = render(viewpoint, src_3dgs, pipe, bg_color)
            viewpoint.load_rgb(render_pkg['render'].detach())
            viewpoint.depth = render_pkg['depth'].squeeze().detach().cpu().numpy()
        else:
            viewpoint.load_rgb()
        converged, pred_tsfm, residual, loss_log = viewpoint_localizer(viewpoint, tgt_3dgs, config["base_lr"])
        pred_list.append(pred_tsfm)
        residual_list.append(residual)
        converged_list.append(converged)
        loss_log_list.append(loss_log)
    
    for viewpoint in tgt_view_list:
        if config["use_render"]:
            render_pkg = render(viewpoint, tgt_3dgs, pipe, bg_color)
            viewpoint.load_rgb(render_pkg['render'].detach())
            viewpoint.depth = render_pkg['depth'].squeeze().detach().cpu().numpy()
        else:
            viewpoint.load_rgb()
        converged, pred_tsfm, residual, loss_log = viewpoint_localizer(viewpoint, src_3dgs, config["base_lr"])
        pred_list.append(pred_tsfm.inverse())
        residual_list.append(residual)
        converged_list.append(converged)
        loss_log_list.append(loss_log)
    
    
    pred_tsfms = torch.stack(pred_list)
    residuals = torch.tensor(residual_list, dtype=torch.float32, device="cuda")
    # probability based on residuals
    inv_residuals = torch.reciprocal(residuals.clamp(min=1e-6))
    prob = inv_residuals / inv_residuals.sum()

    residual_mean = float(residuals.mean().item())
    residual_std = float(residuals.std().item())
    residual_min = float(residuals.min().item())
    converged_ratio = float(np.mean([1.0 if item else 0.0 for item in converged_list]))
    loss_last_values = [float(log[-1]) for log in loss_log_list if len(log) > 0]
    loss_last_mean = float(np.mean(loss_last_values)) if len(loss_last_values) > 0 else float("nan")
    
    M = torch.sum(prob[:, None, None] * pred_tsfms[:,:3,:3], dim=0)
    try:
        R_w = roma.special_procrustes(M)
    except Exception as e:
        print(f"Error in roma.special_procrustes: {e}")
        return {
            'successful': False,
            "pred_tsfm": torch.eye(4).cuda(),
            "gt_tsfm": torch.eye(4).cuda(),
            "overlap": float(init_overlap.item()),
            "residual_mean": residual_mean,
            "residual_std": residual_std,
            "residual_min": residual_min,
            "converged_ratio": converged_ratio,
            "loss_last_mean": loss_last_mean,
        }
    t_w = torch.sum(prob[:, None] * pred_tsfms[:,:3, 3], dim=0)
    
    best_tsfm = torch.eye(4).cuda().float()
    best_tsfm[:3,:3]  = R_w
    best_tsfm[:3, 3]  = t_w
    
    result_dict = {
        "gt_tsfm": gt_tsfm,
        "pred_tsfm": best_tsfm,
        "successful": True,
        "overlap": float(init_overlap.item()),
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "residual_min": residual_min,
        "converged_ratio": converged_ratio,
        "loss_last_mean": loss_last_mean,
    }
    
    if visualize:
        import matplotlib
        import matplotlib.pyplot as plt
        from src.gsr.utils import visualize_registration
        matplotlib.use('TkAgg')
        plt.figure(figsize=(10, 6))
        for log in loss_log_list:
            plt.plot(log)

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss Curves of 10 Independent Optimizations')
        plt.legend([f'Run {i+1}' for i in range(len(loss_log_list))], loc='upper right')
        plt.grid(True)
        plt.show()
        
        visualize_registration(src_3dgs, tgt_3dgs, best_tsfm, gt_tsfm)
    
    del src_3dgs, src_view_list, tgt_3dgs, tgt_view_list
    return result_dict
