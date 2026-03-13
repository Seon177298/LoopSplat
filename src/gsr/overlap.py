import open3d as o3d
import numpy as np
import torch
import faiss
import faiss.contrib.torch_utils
from pycg import vis

from src.utils.utils import batch_search_faiss


def _build_index(points: torch.Tensor):
    cpu_index = faiss.IndexFlatL2(3)
    can_use_gpu = hasattr(faiss, "GpuResourcesVector") and hasattr(faiss, "index_cpu_to_all_gpus")
    if can_use_gpu:
        try:
            gpu_index = faiss.index_cpu_to_all_gpus(cpu_index)
            gpu_index.add(points.float())
            return gpu_index, True
        except Exception:
            pass

    cpu_index.add(points.detach().cpu().float().numpy())
    return cpu_index, False


def _search_distances(indexer, query_points: torch.Tensor, use_gpu: bool) -> torch.Tensor:
    if use_gpu:
        distances, _ = batch_search_faiss(indexer, query_points, 1)
        if not torch.is_tensor(distances):
            distances = torch.as_tensor(distances)
        return distances.squeeze(-1).detach().cpu()

    distances, _ = indexer.search(query_points.detach().cpu().float().numpy(), 1)
    return torch.from_numpy(distances.squeeze(-1))

def get_correspondences(src_pcd, tgt_pcd, trans, search_voxel_size, K=None):
    src_pcd.transform(trans)
    pcd_tree = o3d.geometry.KDTreeFlann(tgt_pcd)

    correspondences = []
    for i, point in enumerate(src_pcd.points):
        [count, idx, _] = pcd_tree.search_radius_vector_3d(point, search_voxel_size)
        if K is not None:
            idx = idx[:K]
        for j in idx:
            correspondences.append([i, j])
    
    correspondences = np.array(correspondences)
    correspondences = torch.from_numpy(correspondences)
    return correspondences

def get_overlap_ratio(source,target,threshold=0.03):
    """
    We compute overlap ratio from source point cloud to target point cloud
    """
    pcd_tree = o3d.geometry.KDTreeFlann(target)
    
    match_count=0
    for i, point in enumerate(source.points):
        [count, _, _] = pcd_tree.search_radius_vector_3d(point, threshold)
        if(count!=0):
            match_count+=1

    overlap_ratio = match_count / min(len(source.points), len(target.points))
    return overlap_ratio

def compute_overlap_gaussians(src_gs, tgt_gs, threshold=0.03):
    """compute the overlap ratio and correspondences between two gaussians

    Args:
        src_gs: _description_
        tgt_ts: _description_
        threshold (float, optional): _description_. Defaults to 0.03.
    """
    src_tensor = src_gs.get_xyz().detach()
    tgt_tensor = tgt_gs.get_xyz().detach()
    threshold_sq = float(threshold) * float(threshold)

    tgt_index, tgt_gpu = _build_index(tgt_tensor)
    src_distances = _search_distances(tgt_index, src_tensor, tgt_gpu)
    mask_src = src_distances < threshold_sq

    src_index, src_gpu = _build_index(src_tensor)
    tgt_distances = _search_distances(src_index, tgt_tensor, src_gpu)
    mask_tgt = tgt_distances < threshold_sq

    if mask_src.numel() == 0 or mask_tgt.numel() == 0:
        return torch.tensor(0.0)

    src_overlap = mask_src.float().mean()
    tgt_overlap = mask_tgt.float().mean()
    return torch.minimum(src_overlap, tgt_overlap)

def visualize_overlap(pc1, pc2, corr):
    import matplotlib.cm as cm
    src_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(pc1.cpu().numpy())
    tgt_pcd = o3d.geometry.PointCloud()
    tgt_pcd.points = o3d.utility.Vector3dVector(pc2.cpu().numpy())
    # corr = get_correspondences(src_pcd, tgt_pcd, np.eye(4), 0.05)
    
    color_1 = cm.tab10(0)
    color_2 = cm.tab10(1)
    overlap_color = cm.tab10(2)
    
    color_src = np.ones_like(pc1.cpu().numpy())
    color_tgt = np.ones_like(pc2.cpu().numpy())
    
    if len(corr)>0:
        color_src[corr[:,0].cpu().numpy()] = np.array(color_1)[:3]
        color_tgt[corr[:,1].cpu().numpy()] = np.array(color_2)[:3]
    
    vis_src = vis.pointcloud(pc1.cpu().numpy(), color=color_src, is_sphere=True)
    vis_tgt = vis.pointcloud(pc2.cpu().numpy(), color=color_tgt, is_sphere=True)
    vis.show_3d([vis_src, vis_tgt],[vis_src], [vis_tgt], use_new_api=True)
