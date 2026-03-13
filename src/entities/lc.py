from argparse import ArgumentParser
import glob
import json
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch, roma
import open3d as o3d
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

from src.entities.logger import Logger
from src.entities.datasets import BaseDataset
from src.entities.gaussian_model import GaussianModel
from src.entities.arguments import OptimizationParams
from src.entities.loop_calibration import LoopTemperatureCalibrator

from src.gsr.descriptor import GlobalDesc
from src.gsr.camera import Camera
from src.gsr.solver import gaussian_registration as gs_reg
from src.gsr.pcr import (preprocess_point_cloud, execute_global_registration)

from src.utils.utils import np2torch, torch2np
from src.utils.graphics_utils import getProjectionMatrix2, focal2fov
from src.utils.eval_utils import eval_ate

class PGO_Edge:
    def __init__(self, src_id, tgt_id, overlap=0.):
        self.src_id = src_id
        self.tgt_id = tgt_id
        self.overlap_ratio = overlap
        self.success = False
        self.transformation = np.identity(4)
        self.information = np.identity(6)
        self.transformation_gt = np.identity(4)
        
    def __str__(self) -> str:
        return f"source_id : {self.src_id}, target_id : {self.tgt_id}, success : {self.success}, \
            transformation : {self.transformation}, information : {self.information}, \
            overlap_ratio : {self.overlap_ratio}, transformation_gt : {self.transformation_gt}"
    
    def __repr__(self) -> str:
        return self.__str__()


class PoseEvalFrame:
    def __init__(self, uid, R, T, R_gt, T_gt, device):
        self.uid = uid
        self.R = R.clone().to(device=device)
        self.T = T.clone().to(device=device)
        self.R_gt = R_gt.clone().to(device=device)
        self.T_gt = T_gt.clone().to(device=device)
        self.device = device

    @classmethod
    def from_camera(cls, camera):
        return cls(
            uid=camera.uid,
            R=camera.R.detach(),
            T=camera.T.detach(),
            R_gt=camera.R_gt.detach(),
            T_gt=camera.T_gt.detach(),
            device=camera.device,
        )

    def update_RT(self, R, t):
        self.R = R.detach().to(device=self.device)
        self.T = t.detach().to(device=self.device)

    @property
    def get_T(self):
        T = torch.eye(4, device=self.device).float()
        T[:3, :3] = self.R
        T[:3, 3] = self.T
        return T

    @property
    def get_T_gt(self):
        T = torch.eye(4, device=self.device).float()
        T[:3, :3] = self.R_gt
        T[:3, 3] = self.T_gt
        return T
    
class Loop_closure(object):
    def __init__(self, config: dict, dataset: BaseDataset, logger: Logger) -> None:
        """ Initializes the LC with a given configuration, dataset, and logger.
        Args:
            config: Configuration dictionary specifying hyperparameters and operational settings.
            dataset: The dataset object providing access to the sequence of frames.
            logger: Logger object for logging the loop closure process.
        """
        self.device = "cuda"
        self.dataset = dataset
        self.logger = logger
        self.config = config
        self.netvlad = GlobalDesc()
        self.submap_lc_info = dict()
        self.submap_id = 0
        self.submap_path = None
        self.pgo_count = 0
        self.n_loop_edges = 0
        self.opt = OptimizationParams(ArgumentParser(description="Training script parameters"))
        self.proj_matrix = getProjectionMatrix2(
                znear=0.01,
                zfar=100.0,
                fx = self.config["cam"]["fx"],
                fy = self.config["cam"]["fx"],
                cx = self.config["cam"]["cx"],
                cy = self.config["cam"]["cy"],
                W = self.config["cam"]["W"],
                H = self.config["cam"]["H"],
            ).T
        self.fovx = focal2fov(self.config["cam"]["fx"], self.config["cam"]["W"])
        self.fovy = focal2fov(self.config["cam"]["fy"], self.config["cam"]["H"])
        self.min_interval = self.config['lc']['min_interval']
        self.loop_min_matches_per_query = int(max(self.config['lc'].get('min_matches_per_query', 0), 0))
        self.loop_max_matches_per_query = int(max(self.config['lc'].get('max_matches_per_query', 0), 0))
        
        # TODO: rename below
        self.config["Training"] = {"edge_threshold": 4.0}
        self.config["Dataset"] = {"type": "replica"}
        
        self.max_correspondence_distance_coarse = self.config['lc']['voxel_size'] * 15
        self.max_correspondence_distance_fine = self.config['lc']['voxel_size'] * 1.5
        calibration_cfg = self.config["lc"].get("calibration", {})
        self.loop_accept_threshold = float(calibration_cfg.get("accept_threshold", 0.6))
        self.loop_accept_min_overlap = max(float(calibration_cfg.get("accept_min_overlap", 0.0)), 0.0)
        self.loop_verify_min_overlap = max(float(calibration_cfg.get("verify_min_overlap", self.loop_accept_min_overlap)), 0.0)
        self.loop_verify_min_converged_ratio = max(float(calibration_cfg.get("verify_min_converged_ratio", 0.0)), 0.0)
        self.loop_verify_max_residual_mean = float(calibration_cfg.get("verify_max_residual_mean", float("inf")))
        if not np.isfinite(self.loop_verify_max_residual_mean):
            self.loop_verify_max_residual_mean = float("inf")
        self.loop_require_adjacency_support = bool(calibration_cfg.get("require_adjacency_support", False))
        self.loop_adjacency_window = int(max(calibration_cfg.get("adjacency_window", 1), 0))
        self.loop_min_supporting_edges = int(max(calibration_cfg.get("min_supporting_edges", 1), 0))
        self.gt_rot_threshold_deg = float(calibration_cfg.get("gt_rot_threshold_deg", 5.0))
        self.gt_trans_threshold_m = float(calibration_cfg.get("gt_trans_threshold_m", 0.5))
        self.enable_online_calibration = bool(calibration_cfg.get("online_update", False))
        self.loop_reject_during_warmup = bool(calibration_cfg.get("reject_during_warmup", False))
        score_cfg = calibration_cfg.get("score", {})
        self.loop_score_overlap_weight = float(score_cfg.get("overlap_weight", 0.45))
        self.loop_score_residual_weight = float(score_cfg.get("residual_weight", 0.35))
        self.loop_score_converged_weight = float(score_cfg.get("converged_weight", 0.20))
        weight_sum = self.loop_score_overlap_weight + self.loop_score_residual_weight + self.loop_score_converged_weight
        if weight_sum <= 1e-8:
            self.loop_score_overlap_weight = 0.45
            self.loop_score_residual_weight = 0.35
            self.loop_score_converged_weight = 0.20
            weight_sum = 1.0
        self.loop_score_overlap_weight /= weight_sum
        self.loop_score_residual_weight /= weight_sum
        self.loop_score_converged_weight /= weight_sum
        self.loop_score_low_overlap_converged_penalty_weight = max(
            float(score_cfg.get("low_overlap_converged_penalty_weight", 0.0)),
            0.0,
        )
        self.loop_score_residual_scale = max(float(score_cfg.get("residual_scale", 1.0)), 1e-6)
        self.loop_score_residual_overlap_floor = max(float(score_cfg.get("residual_overlap_floor", 0.0)), 0.0)
        self.loop_score_overlap_power = max(float(score_cfg.get("overlap_power", 1.0)), 1e-6)
        self.loop_score_min_overlap_for_confidence = max(float(score_cfg.get("min_overlap_for_confidence", 0.0)), 0.0)
        self.loop_score_low_overlap_cap = float(np.clip(score_cfg.get("low_overlap_cap", 1.0), 1e-6, 1.0))
        self.loop_calibrator = LoopTemperatureCalibrator(
            initial_temperature=float(calibration_cfg.get("initial_temperature", 1.0)),
            min_samples=int(calibration_cfg.get("min_samples", 25)),
            update_interval=int(calibration_cfg.get("update_interval", 10)),
            max_history=int(calibration_cfg.get("max_history", 2000)),
        )
        self.loop_ready_min_samples = int(max(calibration_cfg.get("ready_min_samples", self.loop_calibrator.min_samples), 1))
        self.loop_warmup_decision_probability = float(np.clip(calibration_cfg.get("warmup_decision_probability", 0.0), 0.0, 1.0))
        self.loop_event_log_path = Path(self.config["data"]["output_path"]) / "loop_calibration_events.jsonl"
        self.loop_event_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.loop_event_log_path.touch(exist_ok=True)
        hypothesis_cfg = calibration_cfg.get("hypothesis", {})
        self.loop_hypothesis_enabled = bool(hypothesis_cfg.get("enabled", False))
        self.loop_hypothesis_source_window = int(max(hypothesis_cfg.get("source_window", 1), 0))
        self.loop_hypothesis_target_window = int(max(hypothesis_cfg.get("target_window", 1), 0))
        self.loop_hypothesis_min_observations = int(max(hypothesis_cfg.get("min_observations", 2), 1))
        self.loop_hypothesis_max_age_cycles = int(max(hypothesis_cfg.get("max_age_cycles", 3), 1))
        self.loop_hypothesis_max_contradictions = int(max(hypothesis_cfg.get("max_contradictions", 1), 0))
        self.loop_hypothesis_translation_tolerance_m = max(float(hypothesis_cfg.get("translation_tolerance_m", 1.0)), 0.0)
        self.loop_hypothesis_rotation_tolerance_deg = max(float(hypothesis_cfg.get("rotation_tolerance_deg", 10.0)), 0.0)
        self.loop_hypothesis_bank: Dict[int, dict] = {}
        self.loop_hypothesis_next_id = 1
        self.loop_hypothesis_cycle = 0
        
    def update_submaps_info(self, keyframes_info):
        """Update the submaps_info with current submap 

        Args:
            keyframes_info (dict): a dictionary of all submap information for loop closures
        """
        with torch.no_grad():
            kf_ids, submap_desc = [], []
            for key in keyframes_info.keys():
                submap_desc.append(self.netvlad(np2torch(self.dataset[key][1], self.device).permute(2, 0, 1)[None]/255.0))
            submap_desc = torch.cat(submap_desc)
            self_sim = torch.einsum("id,jd->ij", submap_desc, submap_desc)
            score_min, _ = self_sim.topk(max(int(len(submap_desc) * self.config["lc"]["min_similarity"]), 1))
            
        self.submap_lc_info[self.submap_id] = {
                "submap_id": self.submap_id,
                "kf_id": np.array(sorted(list(keyframes_info.keys()))),
                "kf_desc": submap_desc,
                "self_sim": score_min, # per image self similarity within the submap
            }
    
    def submap_loader(self, id: int):
        """load submap data for loop closure

        Args:
            id (int): submap id to load
        """
        submap_dict = torch.load(self.submap_paths[id], map_location=torch.device(self.device))
        gaussians = GaussianModel(sh_degree=0)
        gaussians.restore_from_params(submap_dict['gaussian_params'], self.opt)
        submap_cams = []
        
        for kf_id in submap_dict['submap_keyframes']:
            _, rgb, depth, c2w_gt = self.dataset[kf_id]
            c2w_est = self.c2ws_est[kf_id]
            T_gt = torch.from_numpy(c2w_gt).to(self.device).inverse()
            T_est = torch.linalg.inv(c2w_est).to(self.device)
            cam_i = Camera(kf_id, None, None,
                   T_gt, 
                   self.proj_matrix, 
                   self.config["cam"]["fx"],
                   self.config["cam"]["fx"],
                   self.config["cam"]["cx"],
                   self.config["cam"]["cy"],
                   self.fovx, 
                   self.fovy, 
                   self.config["cam"]["H"], 
                   self.config["cam"]["W"])
            cam_i.R = T_est[:3, :3]
            cam_i.T = T_est[:3, 3]
            rgb_path = self.dataset.color_paths[kf_id]
            depth_path = self.dataset.depth_paths[kf_id]
            depth = np.array(Image.open(depth_path)) / self.config['cam']['depth_scale']
            cam_i.depth = depth
            cam_i.rgb_path = rgb_path
            cam_i.depth_path = depth_path
            cam_i.config = self.config
            submap_cams.append(cam_i)
        
        data_dict = {
            "submap_id": id,
            "gaussians": gaussians,
            "kf_ids": submap_dict['submap_keyframes'],
            "cameras": submap_cams,
            "kf_desc": self.submap_lc_info[id]['kf_desc']
            }
        
        return data_dict

    def submap_eval_frame_loader(self, id: int) -> dict:
        eval_cams = []
        for kf_id in self.submap_lc_info[id]['kf_id']:
            c2w_gt = self.dataset.poses[kf_id]
            c2w_est = self.c2ws_est[kf_id]
            T_gt = torch.from_numpy(c2w_gt).to(self.device).inverse()
            T_est = torch.linalg.inv(c2w_est).to(self.device)
            eval_cams.append(
                PoseEvalFrame(
                    uid=kf_id,
                    R=T_est[:3, :3],
                    T=T_est[:3, 3],
                    R_gt=T_gt[:3, :3],
                    T_gt=T_gt[:3, 3],
                    device=self.device,
                )
            )
        return {
            "submap_id": id,
            "cameras": eval_cams,
        }

    def _capture_eval_cameras(self, submap: dict) -> None:
        for cam in submap['cameras']:
            self.kf_submap_ids.append(submap["submap_id"])
            self.kf_ids.append(cam.uid)
            self.cam_dict[cam.uid] = PoseEvalFrame.from_camera(cam)

    def _release_submap(self, submap: Optional[dict]) -> None:
        if submap is None:
            return
        cameras = submap.get("cameras")
        if cameras is not None:
            for cam in cameras:
                if hasattr(cam, "clean"):
                    cam.clean()

    def _compute_raw_loop_score(self, reg_dict: dict) -> float:
        overlap = float(reg_dict.get("overlap", 0.0))
        overlap = float(np.clip(overlap, 0.0, 1.0))
        overlap_score = float(np.clip(overlap, 0.0, 1.0) ** self.loop_score_overlap_power)

        residual_mean = float(reg_dict.get("residual_mean", 1e6))
        if not np.isfinite(residual_mean):
            residual_mean = 1e6
        residual_score = 1.0 / (1.0 + self.loop_score_residual_scale * max(residual_mean, 0.0))
        if self.loop_score_residual_overlap_floor > 0.0:
            residual_overlap_factor = float(np.clip(overlap / self.loop_score_residual_overlap_floor, 0.0, 1.0))
            residual_score = residual_score * residual_overlap_factor

        converged_ratio = float(reg_dict.get("converged_ratio", 0.0))
        converged_ratio = float(np.clip(converged_ratio, 0.0, 1.0))

        raw_score = (
            self.loop_score_overlap_weight * overlap_score
            + self.loop_score_residual_weight * residual_score
            + self.loop_score_converged_weight * converged_ratio
        )

        low_overlap_converged_penalty = (1.0 - overlap) * converged_ratio
        raw_score -= self.loop_score_low_overlap_converged_penalty_weight * low_overlap_converged_penalty

        if self.loop_score_min_overlap_for_confidence > 0.0 and overlap < self.loop_score_min_overlap_for_confidence:
            overlap_factor = float(np.clip(overlap / self.loop_score_min_overlap_for_confidence, 0.0, 1.0))
            raw_score = raw_score * overlap_factor
            raw_score = min(raw_score, self.loop_score_low_overlap_cap)

        return float(np.clip(raw_score, 1e-6, 1.0 - 1e-6))

    def _is_valid_transformation(self, transformation: np.ndarray) -> bool:
        if transformation.shape != (4, 4):
            return False
        if not np.isfinite(transformation).all():
            return False
        return bool(np.isclose(transformation[3, 3], 1.0))

    def _loop_label_from_gt(self, ae_deg: float, te_m: float) -> int:
        is_true_loop = ae_deg <= self.gt_rot_threshold_deg and te_m <= self.gt_trans_threshold_m
        return int(is_true_loop)

    def _is_calibration_ready(self, sample_count: Optional[int] = None) -> bool:
        if not self.enable_online_calibration:
            return True
        if not self.loop_reject_during_warmup:
            return True
        if sample_count is None:
            sample_count = self.loop_calibrator.get_state().sample_count
        return int(sample_count) >= self.loop_ready_min_samples

    def _log_loop_event(
        self,
        source_id: int,
        target_id: int,
        raw_score: float,
        p_loop: float,
        accepted: bool,
        reason: str,
        reg_dict: dict,
        ae_deg: float,
        te_m: float,
        label: int,
        model_p_loop: Optional[float] = None,
        support_count: Optional[int] = None,
        support_required: Optional[int] = None,
        provisional_accepted: Optional[bool] = None,
        hypothesis_id: Optional[int] = None,
        hypothesis_state: Optional[str] = None,
        hypothesis_support_count: Optional[int] = None,
        hypothesis_contradiction_count: Optional[int] = None,
    ) -> None:
        calibration_state = self.loop_calibrator.get_state()
        if model_p_loop is None:
            model_p_loop = p_loop
        event = {
            "source_id": int(source_id),
            "target_id": int(target_id),
            "raw_score": float(raw_score),
            "p_loop": float(p_loop),
            "model_p_loop": float(model_p_loop),
            "accepted": bool(accepted),
            "reason": reason,
            "gt_rot_error_deg": float(ae_deg),
            "gt_trans_error_m": float(te_m),
            "label": int(label),
            "temperature": float(self.loop_calibrator.temperature),
            "accept_threshold": float(self.loop_accept_threshold),
            "accept_min_overlap": float(self.loop_accept_min_overlap),
            "residual_mean": float(reg_dict.get("residual_mean", float("nan"))),
            "residual_std": float(reg_dict.get("residual_std", float("nan"))),
            "residual_min": float(reg_dict.get("residual_min", float("nan"))),
            "converged_ratio": float(reg_dict.get("converged_ratio", 0.0)),
            "overlap": float(reg_dict.get("overlap", 0.0)),
            "score_overlap_weight": float(self.loop_score_overlap_weight),
            "score_residual_weight": float(self.loop_score_residual_weight),
            "score_converged_weight": float(self.loop_score_converged_weight),
            "score_low_overlap_converged_penalty_weight": float(self.loop_score_low_overlap_converged_penalty_weight),
            "score_residual_scale": float(self.loop_score_residual_scale),
            "score_residual_overlap_floor": float(self.loop_score_residual_overlap_floor),
            "score_overlap_power": float(self.loop_score_overlap_power),
            "score_min_overlap_for_confidence": float(self.loop_score_min_overlap_for_confidence),
            "score_low_overlap_cap": float(self.loop_score_low_overlap_cap),
            "score_low_overlap_converged_penalty": float((1.0 - float(reg_dict.get("overlap", 0.0))) * float(reg_dict.get("converged_ratio", 0.0))),
            "calibration_sample_count": int(calibration_state.sample_count),
            "calibration_ready_min_samples": int(self.loop_ready_min_samples),
            "calibration_ready": bool(self._is_calibration_ready(calibration_state.sample_count)),
            "warmup_reject_enabled": bool(self.loop_reject_during_warmup),
            "verify_min_overlap": float(self.loop_verify_min_overlap),
            "verify_min_converged_ratio": float(self.loop_verify_min_converged_ratio),
            "verify_max_residual_mean": float(self.loop_verify_max_residual_mean),
            "require_adjacency_support": bool(self.loop_require_adjacency_support),
            "adjacency_window": int(self.loop_adjacency_window),
            "min_supporting_edges": int(self.loop_min_supporting_edges),
            "hypothesis_enabled": bool(self.loop_hypothesis_enabled),
            "hypothesis_source_window": int(self.loop_hypothesis_source_window),
            "hypothesis_target_window": int(self.loop_hypothesis_target_window),
            "hypothesis_min_observations": int(self.loop_hypothesis_min_observations),
            "hypothesis_max_age_cycles": int(self.loop_hypothesis_max_age_cycles),
            "hypothesis_max_contradictions": int(self.loop_hypothesis_max_contradictions),
            "hypothesis_translation_tolerance_m": float(self.loop_hypothesis_translation_tolerance_m),
            "hypothesis_rotation_tolerance_deg": float(self.loop_hypothesis_rotation_tolerance_deg),
        }
        if support_count is not None:
            event["support_count"] = int(support_count)
        if support_required is not None:
            event["support_required"] = int(support_required)
        if provisional_accepted is not None:
            event["provisional_accepted"] = bool(provisional_accepted)
        if hypothesis_id is not None:
            event["hypothesis_id"] = int(hypothesis_id)
        if hypothesis_state is not None:
            event["hypothesis_state"] = str(hypothesis_state)
        if hypothesis_support_count is not None:
            event["hypothesis_support_count"] = int(hypothesis_support_count)
        if hypothesis_contradiction_count is not None:
            event["hypothesis_contradiction_count"] = int(hypothesis_contradiction_count)
        self.loop_event_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.loop_event_log_path, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(event) + "\n")

    def _verify_loop_candidate(self, reg_dict: dict) -> Optional[str]:
        overlap_value = float(np.clip(reg_dict.get("overlap", 0.0), 0.0, 1.0))
        if overlap_value < self.loop_verify_min_overlap:
            return "verify_overlap_reject"

        converged_ratio = float(np.clip(reg_dict.get("converged_ratio", 0.0), 0.0, 1.0))
        if converged_ratio < self.loop_verify_min_converged_ratio:
            return "verify_converged_reject"

        residual_mean = float(reg_dict.get("residual_mean", float("inf")))
        if not np.isfinite(residual_mean):
            residual_mean = float("inf")
        if residual_mean > self.loop_verify_max_residual_mean:
            return "verify_residual_reject"

        return None

    def _compact_reg_summary(self, reg_dict: dict) -> dict:
        return {
            "successful": bool(reg_dict.get("successful", False)),
            "overlap": float(reg_dict.get("overlap", 0.0)),
            "residual_mean": float(reg_dict.get("residual_mean", float("nan"))),
            "residual_std": float(reg_dict.get("residual_std", float("nan"))),
            "residual_min": float(reg_dict.get("residual_min", float("nan"))),
            "converged_ratio": float(reg_dict.get("converged_ratio", 0.0)),
            "loss_last_mean": float(reg_dict.get("loss_last_mean", float("nan"))),
            "n_points": int(reg_dict.get("n_points", 0)),
        }

    def _count_adjacent_support(self, edge_list: list, edge_idx: int) -> int:
        if not self.loop_require_adjacency_support or self.loop_min_supporting_edges <= 0:
            return 0
        current = edge_list[edge_idx]
        src_cur = int(current["source_id"])
        tgt_cur = int(current["target_id"])
        support_count = 0
        for idx, candidate in enumerate(edge_list):
            if idx == edge_idx:
                continue
            src_other = int(candidate["source_id"])
            tgt_other = int(candidate["target_id"])
            src_close = abs(src_cur - src_other) <= self.loop_adjacency_window
            tgt_close = abs(tgt_cur - tgt_other) <= self.loop_adjacency_window
            if src_close and tgt_close:
                support_count += 1
        return support_count

    def _transform_delta(self, reference: np.ndarray, candidate: np.ndarray) -> Tuple[float, float]:
        rotation_ref = torch.from_numpy(reference[:3, :3])
        rotation_candidate = torch.from_numpy(candidate[:3, :3])
        rotation_delta_deg = roma.rotmat_geodesic_distance(rotation_ref, rotation_candidate) * 180.0 / torch.pi
        translation_delta_m = np.linalg.norm(reference[:3, 3] - candidate[:3, 3])
        return float(rotation_delta_deg.item()), float(translation_delta_m)

    def _pair_is_near_hypothesis(self, hypothesis: dict, source_id: int, target_id: int) -> bool:
        source_delta = abs(int(hypothesis["source_anchor"]) - int(source_id))
        target_delta = abs(int(hypothesis["target_anchor"]) - int(target_id))
        return source_delta <= self.loop_hypothesis_source_window and target_delta <= self.loop_hypothesis_target_window

    def _transform_is_compatible(self, hypothesis: dict, transformation: np.ndarray) -> bool:
        rotation_delta_deg, translation_delta_m = self._transform_delta(hypothesis["transformation"], transformation)
        return (
            rotation_delta_deg <= self.loop_hypothesis_rotation_tolerance_deg
            and translation_delta_m <= self.loop_hypothesis_translation_tolerance_m
        )

    def _build_hypothesis_record(self, observation: dict) -> dict:
        hypothesis_id = self.loop_hypothesis_next_id
        self.loop_hypothesis_next_id += 1
        observation_key = (int(observation["source_id"]), int(observation["target_id"]))
        return {
            "hypothesis_id": hypothesis_id,
            "state": "proposed",
            "source_anchor": int(observation["source_id"]),
            "target_anchor": int(observation["target_id"]),
            "support_count": 1,
            "contradiction_count": 0,
            "created_cycle": int(self.loop_hypothesis_cycle),
            "last_new_observation_cycle": int(self.loop_hypothesis_cycle),
            "observation_keys": {observation_key},
            "transformation": observation["transformation"],
            "information": observation["information"],
            "reg_summary": observation["reg_summary"],
            "raw_score": float(observation["raw_score"]),
            "decision_p_loop": float(observation["decision_p_loop"]),
            "model_p_loop": float(observation["model_p_loop"]),
            "ae_value": float(observation["ae_value"]),
            "te_value": float(observation["te_value"]),
            "label": int(observation["label"]),
            "best_utility": float(observation["decision_p_loop"]),
        }

    def _update_hypothesis_representative(self, hypothesis: dict, observation: dict) -> None:
        observation_utility = float(observation["decision_p_loop"])
        if observation_utility <= float(hypothesis["best_utility"]):
            return
        hypothesis["source_anchor"] = int(observation["source_id"])
        hypothesis["target_anchor"] = int(observation["target_id"])
        hypothesis["transformation"] = observation["transformation"]
        hypothesis["information"] = observation["information"]
        hypothesis["reg_summary"] = observation["reg_summary"]
        hypothesis["raw_score"] = float(observation["raw_score"])
        hypothesis["decision_p_loop"] = float(observation["decision_p_loop"])
        hypothesis["model_p_loop"] = float(observation["model_p_loop"])
        hypothesis["ae_value"] = float(observation["ae_value"])
        hypothesis["te_value"] = float(observation["te_value"])
        hypothesis["label"] = int(observation["label"])
        hypothesis["best_utility"] = observation_utility

    def _find_best_matching_hypothesis(self, source_id: int, target_id: int, transformation: np.ndarray) -> Optional[dict]:
        best_hypothesis = None
        best_score = None
        for hypothesis in self.loop_hypothesis_bank.values():
            if hypothesis["state"] == "expired":
                continue
            if not self._pair_is_near_hypothesis(hypothesis, source_id, target_id):
                continue
            if not self._transform_is_compatible(hypothesis, transformation):
                continue
            rotation_delta_deg, translation_delta_m = self._transform_delta(hypothesis["transformation"], transformation)
            score = rotation_delta_deg + translation_delta_m
            if best_score is None or score < best_score:
                best_hypothesis = hypothesis
                best_score = score
        return best_hypothesis

    def _find_conflicting_hypothesis(self, source_id: int, target_id: int, transformation: np.ndarray) -> Optional[dict]:
        for hypothesis in self.loop_hypothesis_bank.values():
            if hypothesis["state"] in {"expired", "committed"}:
                continue
            if not self._pair_is_near_hypothesis(hypothesis, source_id, target_id):
                continue
            if self._transform_is_compatible(hypothesis, transformation):
                continue
            return hypothesis
        return None

    def _age_loop_hypotheses(self) -> None:
        expired_ids = []
        for hypothesis_id, hypothesis in self.loop_hypothesis_bank.items():
            if hypothesis["state"] in {"committed", "expired"}:
                continue
            hypothesis_age = int(self.loop_hypothesis_cycle) - int(hypothesis["last_new_observation_cycle"])
            if hypothesis_age > self.loop_hypothesis_max_age_cycles:
                expired_ids.append(hypothesis_id)
        for hypothesis_id in expired_ids:
            del self.loop_hypothesis_bank[hypothesis_id]

    def _ingest_loop_hypothesis(self, observation: dict) -> Tuple[Optional[dict], str]:
        observation_key = (int(observation["source_id"]), int(observation["target_id"]))
        matching_hypothesis = self._find_best_matching_hypothesis(
            source_id=observation["source_id"],
            target_id=observation["target_id"],
            transformation=observation["transformation"],
        )
        if matching_hypothesis is not None:
            if observation_key in matching_hypothesis["observation_keys"]:
                return matching_hypothesis, "duplicate"
            matching_hypothesis["observation_keys"].add(observation_key)
            matching_hypothesis["support_count"] += 1
            matching_hypothesis["last_new_observation_cycle"] = int(self.loop_hypothesis_cycle)
            self._update_hypothesis_representative(matching_hypothesis, observation)
            if matching_hypothesis["support_count"] >= self.loop_hypothesis_min_observations:
                matching_hypothesis["state"] = "committed"
                return matching_hypothesis, "committed"
            matching_hypothesis["state"] = "reinforced"
            return matching_hypothesis, "reinforced"

        conflicting_hypothesis = self._find_conflicting_hypothesis(
            source_id=observation["source_id"],
            target_id=observation["target_id"],
            transformation=observation["transformation"],
        )
        if conflicting_hypothesis is not None and observation_key not in conflicting_hypothesis["observation_keys"]:
            conflicting_hypothesis["contradiction_count"] += 1
            if conflicting_hypothesis["contradiction_count"] > self.loop_hypothesis_max_contradictions:
                conflicting_hypothesis["state"] = "expired"
            else:
                conflicting_hypothesis["state"] = "contradicted"

        new_hypothesis = self._build_hypothesis_record(observation)
        self.loop_hypothesis_bank[new_hypothesis["hypothesis_id"]] = new_hypothesis
        return new_hypothesis, "proposed"

    def _append_committed_hypothesis_edges(self, pose_graph, loop_edges: list) -> bool:
        new_submap_valid_loop = False
        for hypothesis in self.loop_hypothesis_bank.values():
            if hypothesis["state"] != "committed":
                continue
            loop_edges.append((
                int(hypothesis["source_anchor"]),
                int(hypothesis["target_anchor"]),
                float(hypothesis["ae_value"]),
                float(hypothesis["te_value"]),
            ))
            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    int(hypothesis["source_anchor"]),
                    int(hypothesis["target_anchor"]),
                    hypothesis["transformation"],
                    hypothesis["information"],
                    uncertain=True,
                )
            )
            if int(hypothesis["source_anchor"]) == self.submap_id:
                new_submap_valid_loop = True
        return new_submap_valid_loop
    
    def detect_closure(self, query_id: int, final=False):
        """detect closure given a submap_id, we only match it to the submaps before it

        Args:
            query_id (int): the submap id used to detect closure

        Returns:
            torch.Tensor: 1d vector of matched submap_id
        """
        n_submaps = self.submap_id + 1
        query_info = self.submap_lc_info[query_id]
        iterator = range(query_id+1, n_submaps) if final else range(query_id)
        db_info_list = [self.submap_lc_info[i] for i in iterator]
        if len(db_info_list) == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        db_desc_map_id = []
        db_segments = []
        desc_offset = 0
        for db_info in db_info_list:
            n_desc = int(db_info['kf_desc'].shape[0])
            db_desc_map_id += [db_info['submap_id'] for _ in db_info['kf_desc']]
            db_segments.append((int(db_info['submap_id']), desc_offset, desc_offset + n_desc))
            desc_offset += n_desc
        db_desc_map_id = torch.tensor(db_desc_map_id, device=self.device, dtype=torch.long)
        
        query_desc = query_info['kf_desc']
        db_desc = torch.cat([db_info['kf_desc'] for db_info in db_info_list])
        
        with torch.no_grad():
            cross_sim = torch.einsum("id,jd->ij", query_desc, db_desc)
            self_sim = query_info['self_sim']
            matches = torch.argwhere(cross_sim > self_sim[:,[-1]])[:,-1]
            matched_map_ids = db_desc_map_id[matches].unique()
        
        # filter out invalid matches
        filtered_mask = abs(matched_map_ids - query_id) > self.min_interval
        matched_map_ids = matched_map_ids[filtered_mask]
        if matched_map_ids.numel() > 1:
            matched_map_ids = torch.sort(matched_map_ids).values

        if self.loop_min_matches_per_query <= 0 and self.loop_max_matches_per_query <= 0:
            return matched_map_ids

        valid_scores = []
        with torch.no_grad():
            for map_id, start, end in db_segments:
                if abs(map_id - query_id) <= self.min_interval:
                    continue
                if end <= start:
                    continue
                map_max_score = float(cross_sim[:, start:end].max().item())
                valid_scores.append((map_id, map_max_score))

        if len(valid_scores) == 0:
            return matched_map_ids

        valid_scores.sort(key=lambda item: (-item[1], item[0]))
        base_set = set(int(item) for item in matched_map_ids.tolist())
        selected_map_ids = [map_id for map_id, _ in valid_scores if map_id in base_set]

        if self.loop_min_matches_per_query > 0 and len(selected_map_ids) < self.loop_min_matches_per_query:
            for map_id, _ in valid_scores:
                if map_id in base_set:
                    continue
                selected_map_ids.append(map_id)
                if len(selected_map_ids) >= self.loop_min_matches_per_query:
                    break

        if self.loop_max_matches_per_query > 0:
            selected_map_ids = selected_map_ids[:self.loop_max_matches_per_query]

        if len(selected_map_ids) == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)

        return torch.tensor(selected_map_ids, dtype=torch.long, device=self.device)
    
    def construct_pose_graph(self, final=False):
        """Build the pose graph from detected loops

        Returns:
            _type_: _description_
        """
        n_submaps = self.submap_id + 1
        pose_graph = o3d.pipelines.registration.PoseGraph()

        # initialize pose graph node from odometry with identity matrix
        for i in range(n_submaps):
            pose_graph.nodes.append(
                o3d.pipelines.registration.PoseGraphNode(np.identity(4)))

        # log info for edge analysis
        self.cam_dict = dict()
        self.kf_ids, self.kf_submap_ids = [], []
        for submap_id in range(n_submaps):
            eval_submap = self.submap_eval_frame_loader(submap_id)
            self._capture_eval_cameras(eval_submap)
            self._release_submap(eval_submap)
        self.kf_submap_ids = np.array(self.kf_submap_ids)

        odometry_edges, loop_edges = [], []
        provisional_loop_edges = []
        new_submap_valid_loop = False
        if self.loop_hypothesis_enabled:
            self.loop_hypothesis_cycle += 1
            self._age_loop_hypotheses()
        for source_id in tqdm(reversed(range(1, n_submaps))):
            source_submap = self.submap_loader(source_id)
            matches = self.detect_closure(source_id, final)
            iterator = range(source_id+1, n_submaps) if final else range(source_id)
            for target_id in iterator:
                target_submap = self.submap_loader(target_id)
                if abs(target_id - source_id)== 1: # odometry edge
                    reg_dict = self.pairwise_registration(source_submap, target_submap, "identity")
                    transformation = reg_dict['transformation']
                    information = reg_dict['information']
                    pose_graph.edges.append(
                        o3d.pipelines.registration.PoseGraphEdge(source_id,
                                                                target_id,
                                                                transformation,
                                                                information,
                                                                uncertain=False))
                    # analyse 
                    gt_dict = self.pairwise_registration(source_submap, target_submap, "gt")
                    ae = roma.rotmat_geodesic_distance(torch.from_numpy(gt_dict['transformation'][:3,:3]), torch.from_numpy(reg_dict['transformation'][:3, :3])) * 180 /torch.pi
                    te = np.linalg.norm(gt_dict['transformation'][:3,3] - reg_dict["transformation"][:3,3])
                    odometry_edges.append((source_id, target_id, ae.item(), te.item()))
                    # TODO: update odometry edge with the PGO_edge class

                elif target_id in matches: # loop closure edge
                    reg_dict = self.pairwise_registration(source_submap, target_submap, "gs_reg")
                    if not reg_dict['successful']:
                        raw_score = self._compute_raw_loop_score(reg_dict)
                        p_loop = self.loop_calibrator.predict_probability(raw_score)
                        label = 0
                        if self.enable_online_calibration:
                            self.loop_calibrator.add_observation(raw_score, label)
                            p_loop = self.loop_calibrator.predict_probability(raw_score)
                        self._log_loop_event(
                            source_id=source_id,
                            target_id=target_id,
                            raw_score=raw_score,
                            p_loop=p_loop,
                            accepted=False,
                            reason="registration_failed",
                            reg_dict=reg_dict,
                            ae_deg=float("nan"),
                            te_m=float("nan"),
                            label=label,
                        )
                        self._release_submap(target_submap)
                        continue

                    transformation = reg_dict["transformation"]
                    if not self._is_valid_transformation(transformation):
                        raw_score = self._compute_raw_loop_score(reg_dict)
                        p_loop = self.loop_calibrator.predict_probability(raw_score)
                        label = 0
                        if self.enable_online_calibration:
                            self.loop_calibrator.add_observation(raw_score, label)
                            p_loop = self.loop_calibrator.predict_probability(raw_score)
                        self._log_loop_event(
                            source_id=source_id,
                            target_id=target_id,
                            raw_score=raw_score,
                            p_loop=p_loop,
                            accepted=False,
                            reason="invalid_transform",
                            reg_dict=reg_dict,
                            ae_deg=float("nan"),
                            te_m=float("nan"),
                            label=label,
                        )
                        self._release_submap(target_submap)
                        continue

                    gt_dict = self.pairwise_registration(source_submap, target_submap, "gt")
                    ae = roma.rotmat_geodesic_distance(
                        torch.from_numpy(reg_dict['transformation'][:3, :3]),
                        torch.from_numpy(gt_dict['transformation'][:3, :3]),
                    ) * 180 / torch.pi
                    te = np.linalg.norm(gt_dict['transformation'][:3, 3] - reg_dict["transformation"][:3, 3])
                    ae_value = float(ae.item())
                    te_value = float(te.item())
                    label = self._loop_label_from_gt(ae_value, te_value)

                    raw_score = self._compute_raw_loop_score(reg_dict)
                    sample_count_before = self.loop_calibrator.get_state().sample_count
                    model_p_loop = self.loop_calibrator.predict_probability(raw_score)
                    if self.enable_online_calibration:
                        self.loop_calibrator.add_observation(raw_score, label)
                        model_p_loop = self.loop_calibrator.predict_probability(raw_score)

                    calibration_ready = self._is_calibration_ready(sample_count_before)
                    decision_p_loop = model_p_loop
                    if not calibration_ready and self.loop_reject_during_warmup:
                        decision_p_loop = min(decision_p_loop, self.loop_warmup_decision_probability)

                    reason = "calibrated_reject"
                    accepted = decision_p_loop >= self.loop_accept_threshold
                    if not accepted and not calibration_ready and self.loop_reject_during_warmup:
                        reason = "warmup_reject"
                    if not accepted:
                        self._log_loop_event(
                            source_id=source_id,
                            target_id=target_id,
                            raw_score=raw_score,
                            p_loop=decision_p_loop,
                            model_p_loop=model_p_loop,
                            accepted=False,
                            reason=reason,
                            reg_dict=self._compact_reg_summary(reg_dict),
                            ae_deg=ae_value,
                            te_m=te_value,
                            label=label,
                            provisional_accepted=False,
                        )
                        continue

                    verify_reason = None
                    overlap_value = float(np.clip(reg_dict.get("overlap", 0.0), 0.0, 1.0))
                    if overlap_value < self.loop_accept_min_overlap:
                        verify_reason = "overlap_reject"
                    if verify_reason is None:
                        verify_reason = self._verify_loop_candidate(reg_dict)
                    if verify_reason is not None:
                        self._log_loop_event(
                            source_id=source_id,
                            target_id=target_id,
                            raw_score=raw_score,
                            p_loop=decision_p_loop,
                            model_p_loop=model_p_loop,
                            accepted=False,
                            reason=verify_reason,
                            reg_dict=self._compact_reg_summary(reg_dict),
                            ae_deg=ae_value,
                            te_m=te_value,
                            label=label,
                            provisional_accepted=False,
                        )
                        self._release_submap(target_submap)
                        continue

                    compact_reg_summary = self._compact_reg_summary(reg_dict)
                    observation = {
                        "source_id": source_id,
                        "target_id": target_id,
                        "ae_value": ae_value,
                        "te_value": te_value,
                        "transformation": transformation,
                        "information": reg_dict["information"],
                        "reg_summary": compact_reg_summary,
                        "raw_score": raw_score,
                        "decision_p_loop": decision_p_loop,
                        "model_p_loop": model_p_loop,
                        "label": label,
                    }
                    if self.loop_hypothesis_enabled:
                        hypothesis, hypothesis_reason = self._ingest_loop_hypothesis(observation)
                        if source_id == self.submap_id and hypothesis_reason != "duplicate":
                            new_submap_valid_loop = True
                        if hypothesis_reason == "duplicate":
                            continue
                        if hypothesis is None:
                            continue
                        hypothesis_committed = hypothesis_reason == "committed"
                        self._log_loop_event(
                            source_id=source_id,
                            target_id=target_id,
                            raw_score=raw_score,
                            p_loop=decision_p_loop,
                            model_p_loop=model_p_loop,
                            accepted=hypothesis_committed,
                            reason=f"hypothesis_{hypothesis_reason}",
                            reg_dict=compact_reg_summary,
                            ae_deg=ae_value,
                            te_m=te_value,
                            label=label,
                            provisional_accepted=not hypothesis_committed,
                            hypothesis_id=hypothesis["hypothesis_id"],
                            hypothesis_state=hypothesis["state"],
                            hypothesis_support_count=hypothesis["support_count"],
                            hypothesis_contradiction_count=hypothesis["contradiction_count"],
                        )
                        self._release_submap(target_submap)
                        continue

                    provisional_loop_edges.append(observation)
                self._release_submap(target_submap)

            if source_id == self.submap_id and not new_submap_valid_loop:
                self._release_submap(source_submap)
                break    
            self._release_submap(source_submap)
                
        if self.loop_hypothesis_enabled:
            new_submap_valid_loop = self._append_committed_hypothesis_edges(pose_graph, loop_edges) or new_submap_valid_loop
        else:
            for idx, candidate in enumerate(provisional_loop_edges):
                support_count = self._count_adjacent_support(provisional_loop_edges, idx)
                requires_support = self.loop_require_adjacency_support and self.loop_min_supporting_edges > 0
                if requires_support and support_count < self.loop_min_supporting_edges:
                    reject_reason = "adjacency_reject" if support_count == 0 else "maturation_reject"
                    self._log_loop_event(
                        source_id=candidate["source_id"],
                        target_id=candidate["target_id"],
                        raw_score=candidate["raw_score"],
                        p_loop=candidate["decision_p_loop"],
                        model_p_loop=candidate["model_p_loop"],
                        accepted=False,
                        reason=reject_reason,
                        reg_dict=candidate["reg_summary"],
                        ae_deg=candidate["ae_value"],
                        te_m=candidate["te_value"],
                        label=candidate["label"],
                        support_count=support_count,
                        support_required=self.loop_min_supporting_edges,
                        provisional_accepted=True,
                    )
                    continue

                self._log_loop_event(
                    source_id=candidate["source_id"],
                    target_id=candidate["target_id"],
                    raw_score=candidate["raw_score"],
                    p_loop=candidate["decision_p_loop"],
                    model_p_loop=candidate["model_p_loop"],
                    accepted=True,
                    reason="accepted",
                    reg_dict=candidate["reg_summary"],
                    ae_deg=candidate["ae_value"],
                    te_m=candidate["te_value"],
                    label=candidate["label"],
                    support_count=support_count,
                    support_required=self.loop_min_supporting_edges if requires_support else 0,
                    provisional_accepted=True,
                )

                loop_edges.append((candidate["source_id"], candidate["target_id"], candidate["ae_value"], candidate["te_value"]))
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        candidate["source_id"],
                        candidate["target_id"],
                        candidate["transformation"],
                        candidate["information"],
                        uncertain=True,
                    )
                )
                new_submap_valid_loop = True

        return pose_graph, odometry_edges, loop_edges
    
    def loop_closure(self, estimated_c2ws, final=False):
        '''
        Compute loop closure correction
        
        returns: 
            None or the pose correction for each submap
        '''
        
        print("\nDetecting loop closures ...")
        # first see if current submap generates any new edge to the pose graph
        correction_list = []
        self.c2ws_est = estimated_c2ws.detach()        
        submap_root = self.submap_path
        if submap_root is None:
            raise RuntimeError("Loop closure submap_path is not set.")
        self.submap_paths = sorted(glob.glob(str(submap_root / "*.ckpt")), key=lambda x: int(x.split('/')[-1][:-5]))
        
        
        if self.submap_id<3 or len(self.detect_closure(self.submap_id)) == 0:
            print(f"\nNo loop closure detected at submap no.{self.submap_id}")
            return correction_list
        
        pose_graph, odometry_edges, loop_edges = self.construct_pose_graph(final)
        
        # save pgo edge analysis result
        
        if len(loop_edges)>0 and len(loop_edges) > self.n_loop_edges: 
            
            print("Optimizing PoseGraph ...")
            option = o3d.pipelines.registration.GlobalOptimizationOption(
                max_correspondence_distance=self.max_correspondence_distance_fine,
                edge_prune_threshold=self.config['lc']['pgo_edge_prune_thres'],
                reference_node=0)
            o3d.pipelines.registration.global_optimization(
                pose_graph,
                o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
                o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
                option)
            
            self.pgo_count += 1
            self.n_loop_edges = len(loop_edges)
            
            for id in range(self.submap_id+1):
                submap_correction = {
                    'submap_id': id,
                    "correct_tsfm": pose_graph.nodes[id].pose}
                correction_list.append(submap_correction)
                
            self.analyse_pgo(odometry_edges, loop_edges, pose_graph)
        
        else:
            print("No valid loop edges or new loop edges. Skipping ...")
            
        return correction_list
    
    def analyse_pgo(self, odometry_edges, loop_edges, pose_graph):
        """analyse the results from pose graph optimization

        Args:
            odometry_edges (list): list of error in odometry edges
            loop_edges (list): list of error in loop edges
        """
        pgo_save_path = Path(self.config["data"]["output_path"])/"pgo"/str(self.pgo_count)
        pgo_save_path.mkdir(parents=True, exist_ok=True)
        
        print("Evaluating ATE before pgo ...")
        try:
            eval_ate(self.cam_dict, self.kf_ids, str(pgo_save_path/"before"), 100, final=True)
        except Exception as exc:
            print(f"Skipping ATE-before-PGO evaluation: {exc}")
        
        corrected_cams = {}
        corrected_ids = []
        for i, node in enumerate(pose_graph.nodes):
            for kf_id in self.submap_lc_info[i]['kf_id']:
                cam = self.cam_dict[kf_id]
                updated_RT = (cam.get_T @ torch.from_numpy(node.pose).cuda().float().inverse())
                cam.update_RT(updated_RT[:3, :3], updated_RT[:3, 3])
                corrected_cams[cam.uid] = cam
                corrected_ids.append(cam.uid)
        print("Evaluating ATE after pgo ...")
        try:
            eval_ate(corrected_cams, self.kf_ids, str(pgo_save_path/"after_gs"), None, True)
        except Exception as exc:
            print(f"Skipping ATE-after-PGO evaluation: {exc}")
        
        submap_cams = {}
        for i in range(len(self.submap_lc_info)):
            global_kf = self.cam_dict[self.submap_lc_info[i]['kf_id'][0]]
            corr_delta = global_kf.get_T.inverse() @ global_kf.get_T_gt
            for kf_id in self.submap_lc_info[i]['kf_id']:
                cam = self.cam_dict[kf_id]
                updated_RT = (cam.get_T @ corr_delta)
                cam.update_RT(updated_RT[:3, :3], updated_RT[:3, 3])
                submap_cams[cam.uid] = cam
        print("Evaluating ATE within each submap ...")
        try:
            eval_ate(corrected_cams, self.kf_ids, str(pgo_save_path/"submap"), None, True)
        except Exception as exc:
            print(f"Skipping ATE-submap evaluation: {exc}")
        
        # save edge errors
        odometry_re_errors = [edge[2] for edge in odometry_edges]
        loop_re_errors = [edge[2] for edge in loop_edges]
        odometry_te_errors = [edge[3]*100 for edge in odometry_edges]
        loop_te_errors = [edge[3]*100 for edge in loop_edges]

        # create plot for rotation errors  
        # Combine errors and create labels
        all_errors = odometry_re_errors + loop_re_errors
        all_edges = odometry_edges + loop_edges
        colors = ['blue'] * len(odometry_re_errors) + ['orange'] * len(loop_re_errors)
        labels = ['Odometry'] * len(odometry_re_errors) + ['Loop Closure'] * len(loop_re_errors)

        # Calculate the medians
        median_odometry_error = np.median(odometry_re_errors)
        median_loop_error = np.median(loop_re_errors)

        # Create bar plot
        plt.figure(figsize=(12, 6))

        # Plot each error as a separate bar
        for i in range(len(all_errors)):
            plt.bar(i, all_errors[i], color=colors[i], label=labels[i] if i == 0 or labels[i] != labels[i-1] else "")

        # Plot the median lines
        plt.axhline(y=median_odometry_error, color='blue', linestyle='--', label=f'Median Odometry Error: {median_odometry_error:.2f} degrees')
        plt.axhline(y=median_loop_error, color='orange', linestyle='--', label=f'Median Loop Error: {median_loop_error:.2f} degrees')

        # Add labels, title, and legend
        plt.xlabel('Edges')
        plt.ylabel('Error (degrees)')
        plt.title('Odometry and Loop Closure Edge Errors with Medians')
        plt.legend()

        # Set x-ticks to show edge labels
        plt.xticks(range(len(all_errors)), labels, rotation=90)

        plt.tight_layout()
        plot_filename = pgo_save_path/"submap_all_edge_ae.png"
        plt.savefig(plot_filename)
        
        # create plot for translational errors  
        # Combine errors and create labels
        all_errors = odometry_te_errors + loop_te_errors
        all_edges = odometry_edges + loop_edges
        colors = ['blue'] * len(odometry_re_errors) + ['orange'] * len(loop_re_errors)
        labels = ['Odometry'] * len(odometry_re_errors) + ['Loop Closure'] * len(loop_re_errors)

        # Calculate the medians
        median_odometry_error = np.median(odometry_te_errors)
        median_loop_error = np.median(loop_te_errors)

        # Create bar plot
        plt.figure(figsize=(12, 6))

        # Plot each error as a separate bar
        for i in range(len(all_errors)):
            plt.bar(i, all_errors[i], color=colors[i], label=labels[i] if i == 0 or labels[i] != labels[i-1] else "")

        # Plot the median lines
        plt.axhline(y=median_odometry_error, color='blue', linestyle='--', label=f'Median Odometry Error: {median_odometry_error:.2f} cm')
        plt.axhline(y=median_loop_error, color='orange', linestyle='--', label=f'Median Loop Error: {median_loop_error:.2f} cm')

        # Add labels, title, and legend
        plt.xlabel('Edges')
        plt.ylabel('Error (cm)')
        plt.title('Odometry and Loop Closure Edge Errors with Medians')
        plt.legend()

        # Set x-ticks to show edge labels
        plt.xticks(range(len(all_errors)), labels, rotation=90)

        plt.tight_layout()
        plot_filename = pgo_save_path/"submap_all_edge_te.png"
        plt.savefig(plot_filename)
        return
    
    def submap_to_segment(self, submap):
        segment = {
            "points": submap['gaussians'].get_xyz().detach().cpu(),
            "keyframe": submap['cameras'][0].get_T.detach().cpu(),
            "gt_camera": submap['cameras'][0].get_T_gt.detach().cpu(),
        }
        return segment

    def pairwise_registration(self, submap_source, submap_target, method="gs_reg"):

        segment_source = self.submap_to_segment(submap_source)
        segment_target = self.submap_to_segment(submap_target)
        max_correspondence_distance_coarse = 0.3
        max_correspondence_distance_fine = 0.03

        source_points = segment_source["points"]
        target_points = segment_target["points"]

        # source_colors = segment_source["points_color"]
        # target_colors = segment_target["points_color"]

        cloud_source = o3d.geometry.PointCloud()
        cloud_source.points = o3d.utility.Vector3dVector(np.array(source_points))
        # cloud_source.colors = o3d.utility.Vector3dVector(np.array(source_colors))
        cloud_source.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50))
        keyframe_source = segment_source["keyframe"]
        camera_location_source = keyframe_source[:3, 3].cpu().numpy()
        cloud_source.orient_normals_towards_camera_location(
            camera_location=camera_location_source)

        cloud_target = o3d.geometry.PointCloud()
        cloud_target.points = o3d.utility.Vector3dVector(np.array(target_points))
        # cloud_target.colors = o3d.utility.Vector3dVector(np.array(target_colors))
        cloud_target.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50))
        keyframe_target = segment_target["keyframe"]
        camera_location_target = keyframe_target[:3, 3].cpu().numpy()
        cloud_target.orient_normals_towards_camera_location(
            camera_location=camera_location_target)
        
        output = dict()
        if method == "gt":
            gt_source = segment_source["gt_camera"]
            gt_target = segment_target["gt_camera"]
            delta_src = gt_source.inverse() @ keyframe_source
            delta_tgt = gt_target.inverse() @ keyframe_target
            delta = delta_tgt.inverse() @ delta_src
            output["transformation"] = np.array(delta)
        elif method == "icp":
            icp_coarse = o3d.pipelines.registration.registration_icp(
                cloud_source, cloud_target, max_correspondence_distance_coarse, np.identity(
                    4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane())
            icp_fine = o3d.pipelines.registration.registration_icp(
                cloud_source, cloud_target, max_correspondence_distance_fine,
                icp_coarse.transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane())
            delta = icp_fine.transformation
            output["transformation"] = np.array(delta)
        elif method == "robust_icp":
            voxel_size = 0.04
            sigma = 0.01

            source_down, source_fpfh = preprocess_point_cloud(
                cloud_source, voxel_size, camera_location_source)
            target_down, target_fpfh = preprocess_point_cloud(
                cloud_target, voxel_size, camera_location_target)
            
            tic = time.perf_counter()

            result_ransac = execute_global_registration(
                source_down, target_down, source_fpfh, target_fpfh, voxel_size)

            loss = o3d.pipelines.registration.TukeyLoss(k=sigma)
            icp_fine = o3d.pipelines.registration.registration_icp(
                cloud_source, cloud_target, max_correspondence_distance_fine,
                result_ransac.transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(loss))
            
            toc = time.perf_counter()
            delta = icp_fine.transformation

            # compute success to gt delta
            gt_source = segment_source["gt_camera"]
            gt_target = segment_target["gt_camera"]
            rel_gt = gt_source@gt_target.inverse()
            delta_gt = rel_gt@keyframe_target@keyframe_source.inverse()
            output["transformation_gt_mag"] = torch.abs(delta_gt).mean().item()
            output["transformation_mag"] = torch.abs(
                torch.tensor(delta)).mean().item()
            output["transformation"] = np.array(delta)
            output["fitness"] = icp_fine.fitness
            output["inlier_rmse"] = icp_fine.inlier_rmse
            output["registration_time"] = toc-tic

        elif method == "identity":
            delta = np.identity(4)
            output["transformation"] = delta

        elif method == "gs_reg":
            res = gs_reg(submap_source, submap_target, self.config['lc']['registration'])
            delta = res['pred_tsfm'].cpu().numpy()
            output["transformation"] = delta
            output["successful"] = res["successful"]
            output["overlap"] = float(res.get("overlap", 0.0))
            output["residual_mean"] = float(res.get("residual_mean", float("nan")))
            output["residual_std"] = float(res.get("residual_std", float("nan")))
            output["residual_min"] = float(res.get("residual_min", float("nan")))
            output["converged_ratio"] = float(res.get("converged_ratio", 0.0))
            output["loss_last_mean"] = float(res.get("loss_last_mean", float("nan")))
                
        else:
            raise NotImplementedError("Unknown registration method!")

        output["information"] = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            cloud_source,
            cloud_target,
            max_correspondence_distance_fine,
            np.array(delta)
        )

        output["n_points"] = min(len(cloud_source.points),
                                len(cloud_target.points))
        return output
    
