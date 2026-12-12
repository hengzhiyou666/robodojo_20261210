"""Generate ARX X5 grasp candidates from a segmented RoboDojo world point cloud."""

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
GRASPGENX = ROOT / "5_references" / "GraspGenX"


def gripper_root_to_link6(urdf: Path) -> np.ndarray:
    joint = ET.parse(urdf).find("./joint[@name='world_joint']")
    if joint is None or joint.get("type") != "fixed" or joint.find("./child[@link='link6']") is None:
        raise ValueError(f"未找到 ARX X5 夹爪根到 link6 的固定变换: {urdf}")
    origin = joint.find("origin")
    if origin is None:
        raise ValueError(f"ARX X5 world_joint 缺少 origin: {urdf}")
    transform = np.eye(4)
    rpy = [float(value) for value in origin.attrib["rpy"].split()]
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = [float(value) for value in origin.attrib["xyz"].split()]
    return transform


def table_clearance(grasps, mesh_vertices, alignment, pregrasp_distance_m):
    """Minimum open-gripper height above the tabletop during straight approach."""
    table = np.asarray(alignment["table_pose_world"], dtype=float)
    dimensions = np.asarray(alignment["table_dims_m"], dtype=float)
    if (
        table.shape != (7,) or dimensions.shape != (3,) or not np.isfinite(table).all()
        or not np.isfinite(dimensions).all() or (dimensions <= 0).any()
    ):
        raise ValueError("桌板报告中的尺寸或位姿无效")
    normal = Rotation.from_quat(table[3:], scalar_first=True).as_matrix()[:, 2]
    normal_in_gripper = grasps[:, :3, :3].transpose(0, 2, 1) @ normal
    mesh_height = (mesh_vertices @ normal_in_gripper.T).min(axis=0)
    grasp_height = mesh_height + (grasps[:, :3, 3] - table[:3]) @ normal - dimensions[2] / 2
    pregrasp_height = grasp_height - pregrasp_distance_m * normal_in_gripper[:, 2]
    return np.minimum(grasp_height, pregrasp_height)


def _supported_tip_grasp(local_points, lower, upper, tip, center_x):
    """Check both sides of a thin part inside the shared distal finger strip."""
    # The end of the X5 finger is narrower than the nominal sweep volume.
    left, right = tip[tip[:, 0] < center_x], tip[tip[:, 0] > center_x]
    if not len(left) or not len(right):
        return False
    y_min = max(lower[1], left[:, 1].min(), right[:, 1].min())
    y_max = min(upper[1], left[:, 1].max(), right[:, 1].max())
    x, y, z = local_points.T
    strip = (y >= y_min) & (y <= y_max) & (z >= lower[2])
    # Check the aperture before clipping. A wide surface can otherwise appear
    # to fit just because its outer samples were discarded.
    if np.any(strip & ((x < lower[0]) | (x > upper[0]))):
        return False
    supported = x[strip & (z <= upper[2])]
    return np.count_nonzero(supported < center_x) >= 4 and np.count_nonzero(supported > center_x) >= 4


def adjust_tabletop_grasps(grasps, clearance, points_world, mesh_vertices, alignment, sweep_volume,
                           *, sources=None, fingertip_depth=None):
    """Raise near-table top grasps when the measured object still fits between the fingers."""
    margin = 0.0015  # m, clearance after rounding and tabletop calibration
    table = np.asarray(alignment["table_pose_world"], dtype=float)
    normal = Rotation.from_quat(table[3:], scalar_first=True).as_matrix()[:, 2]
    heights = (points_world - table[:3]) @ normal - alignment["table_dims_m"][2] / 2
    points = points_world[heights > margin]
    adjusted = np.array(grasps, copy=True)
    shifts = np.zeros(len(grasps))
    if len(points) < 8:
        return adjusted, shifts

    # Keep the normal adjustment bounded by the observed height.
    extent, center = np.asarray(sweep_volume, dtype=float).reshape(2, 3)
    height = float(np.quantile(heights, 0.95))
    maximum_raise = min(height - margin, float(extent[2] / 3))
    needed = margin - clearance
    approach = grasps[:, :3, 2] @ normal
    top_down = approach < -0.90
    eligible = np.flatnonzero(top_down & (needed > 0) & (needed <= maximum_raise))
    lower, upper = center - extent / 2, center + extent / 2
    # The collision mesh reaches beyond the nominal GraspGenX fingertip.
    upper[2] = max(upper[2], float(np.max(mesh_vertices[:, 2]) - margin))
    for index in eligible:
        position = grasps[index, :3, 3] + needed[index] * normal
        local_points = (points - position) @ grasps[index, :3, :3]
        within = ((local_points >= lower) & (local_points <= upper)).all(axis=1)
        if np.count_nonzero(within) >= 8:
            adjusted[index, :3, 3] = position
            shifts[index] = needed[index]
    if shifts.any() or np.any(clearance >= 0) or sources is None or fingertip_depth is None:
        return adjusted, shifts

    # GraspMoE anchors its OBB poses at the *nominal* tip (143 mm on X5).
    # The mesh reaches ~158 mm. On very thin parts even its shallowest top
    # pose therefore intersects the table by more than the object's height.
    mesh_depth = float(mesh_vertices[:, 2].max())
    overhang = mesh_depth - float(fingertip_depth)
    if not 2 * margin < height < overhang:
        return adjusted, shifts
    vertical = np.isclose(approach, -1.0, atol=1e-6, rtol=0)
    limit = min(overhang, float(extent[2] / 3))
    recoverable = (np.asarray(sources) == "obb") & vertical & (needed <= limit)
    upper[2] = mesh_depth - margin
    tip = mesh_vertices[mesh_vertices[:, 2] >= upper[2]]
    for index in np.flatnonzero(recoverable):
        # Round outward, as GraspGenX returns float32 transforms.
        position = grasps[index, :3, 3] + (needed[index] + 1e-6) * normal
        local_points = (points - position) @ grasps[index, :3, :3]
        if _supported_tip_grasp(local_points, lower, upper, tip, center[0]):
            adjusted[index, :3, 3] = position
            shifts[index] = needed[index] + 1e-6
    print(f"薄件指尖校正：表面高度 {height * 1000:.2f} mm，"
          f"{np.count_nonzero(shifts)}/{np.count_nonzero(recoverable)} 个顶抓有双侧点云支撑", flush=True)
    return adjusted, shifts


def link6_candidates(
    grasps, scores, root_to_link6, *, top_k, pregrasp_distance_m, sources=None, clearance=None, table_shifts=None,
):
    grasps = np.asarray(grasps)
    scores = np.asarray(scores)
    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4) or scores.shape != (len(grasps),):
        raise ValueError("GraspGenX 返回的位姿和分数尺寸异常")
    valid = np.isfinite(scores) & np.isfinite(grasps).all(axis=(1, 2))
    valid &= np.isclose(grasps[:, 3, :], [0, 0, 0, 1]).all(axis=1)
    if clearance is not None:
        clear = np.isfinite(clearance) & (clearance >= 0)
        print(f"桌面几何筛选: {int((valid & clear).sum())}/{int(valid.sum())} 个候选通过", flush=True)
        finite = valid & np.isfinite(clearance)
        if finite.any() and not (valid & clear).any():
            penetration_mm = -1000 * float(np.max(clearance[finite]))
            raise ValueError(f"没有候选通过位姿和桌面几何筛选，"
                             f"最浅的夹爪碰撞网格仍穿入桌面 {penetration_mm:.2f} mm")
        valid &= clear
    if not valid.any():
        raise ValueError("没有候选通过位姿和桌面几何筛选" if clearance is not None else "GraspGenX 没有返回有效候选")

    indices = np.flatnonzero(valid)
    order = indices[np.argsort(-scores[indices], kind="stable")[:top_k]]
    ranked_grasps = grasps[order]
    link6_in_world = ranked_grasps @ root_to_link6
    positions = link6_in_world[:, :3, 3]
    # The GraspGenX gripper's local +Z follows the fingers towards the object.
    pregrasp_positions = positions - pregrasp_distance_m * ranked_grasps[:, :3, 2]
    quaternions = Rotation.from_matrix(link6_in_world[:, :3, :3]).as_quat(scalar_first=True)
    candidates = []
    for index, position, pregrasp, quaternion in zip(order, positions, pregrasp_positions, quaternions, strict=True):
        candidate = {
            "score": float(scores[index]),
            "grasp_pose": [*position.tolist(), *quaternion.tolist()],
            "pregrasp_pose": [*pregrasp.tolist(), *quaternion.tolist()],
        }
        if sources is not None:
            candidate["source"] = sources[index]
        if clearance is not None:
            candidate["min_table_clearance_m"] = float(clearance[index])
        if table_shifts is not None and table_shifts[index] > 0:
            candidate["table_adjustment_m"] = float(table_shifts[index])
        candidates.append(candidate)
    return candidates


def generate_grasp_pose(points_world, *, top_k=10, pregrasp_distance_m=0.06, planner="diffusion", alignment=None,
                        adjust_tabletop=False):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("当前进程无法访问 CUDA，请从本机 GPU 终端执行")

    weights_dir = Path(os.environ.setdefault("GRASPGENX_CHECKPOINT_DIR", str(ROOT / "1_models" / "GraspGenX")))
    descriptions_dir = Path(os.environ.setdefault(
        "GRASPGENX_GRIPPER_CFG_DIR", str(GRASPGENX / "ext" / "gripper_descriptions")
    ))
    gripper_assets = descriptions_dir / "gripper_descriptions" / "assets" / "x_grippers" / "arx_x5"
    release_dir = weights_dir / "release"
    if not release_dir.is_dir():
        raise FileNotFoundError(f"未找到 GraspGenX 权重目录: {release_dir}")
    root_to_link6 = gripper_root_to_link6(gripper_assets / "gripper.urdf")

    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    config = load_model_cfg(str(release_dir / "gen"), str(release_dir / "dis"))
    sampler = GraspGenXSampler(config, gripper_name="arx_x5", assets_dir=str(GRASPGENX / "assets"))
    sources = None
    if planner == "graspmoe":
        from graspgenx.samplers import run_planner_on_object

        grasps, scores, sources, _ = run_planner_on_object(
            points_world, sampler, planner=planner, grasp_threshold=-1.0, num_grasps=100,
            topk_num_grasps=-1, moe_obb_density="dense-topandside", moe_num_yaws=8,
            moe_z_offsets_cm=(-4, -2, 0), moe_obb_position_spacing_cm=2.0,
        )
    else:
        poses_tensor, scores_tensor = GraspGenXSampler.run_inference(
            points_world, sampler, grasp_threshold=-1.0, num_grasps=100, topk_num_grasps=100, max_tries=1,
        )
        grasps, scores = poses_tensor.cpu().numpy(), scores_tensor.cpu().numpy()
    if not len(grasps):
        raise ValueError("GraspGenX 没有生成候选")

    clearance = None
    table_shifts = None
    if alignment is not None:
        gripper = sampler.get_gripper_info()
        mesh = gripper.collision_mesh
        if mesh is None or not len(mesh.vertices):
            raise ValueError("ARX X5 夹爪碰撞网格为空")
        vertices = np.asarray(mesh.vertices)
        clearance = table_clearance(grasps, vertices, alignment, pregrasp_distance_m)
        if adjust_tabletop:
            grasps, table_shifts = adjust_tabletop_grasps(
                grasps, clearance, points_world, vertices, alignment, gripper.sweep_volume,
                sources=sources, fingertip_depth=gripper.depth,
            )
            if table_shifts.any():
                clearance = table_clearance(grasps, vertices, alignment, pregrasp_distance_m)
            print(f"桌面自适应修正：{int(np.count_nonzero(table_shifts))} 个顶抓候选", flush=True)
    candidates = link6_candidates(
        grasps, scores, root_to_link6, top_k=top_k, pregrasp_distance_m=pregrasp_distance_m,
        sources=sources, clearance=clearance, table_shifts=table_shifts,
    )
    return {
        "frame": "world",
        "link": "link6",
        "pose_order": ["x", "y", "z", "qw", "qx", "qy", "qz"],
        "planner": planner,
        "pregrasp_distance_m": pregrasp_distance_m,
        "candidates": candidates,
    }


def main():
    prefix = "[pickup] " if os.environ.get("ROBODOJO_PICKUP_WORKER") == "1" else ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-cloud", type=Path, required=True, help="含 pc 字段的世界坐标系点云 JSON")
    parser.add_argument("--output", type=Path, required=True, help="新建的候选位姿 JSON 文件")
    parser.add_argument("--planner", choices=("diffusion", "graspmoe"), default="diffusion",
                        help="默认扩散模式保留前十，GraspMoE 模式保留全部通过筛选的候选")
    parser.add_argument("--table-alignment", type=Path, help="同场景桌板对齐报告，启用夹爪与桌面的几何筛选")
    parser.add_argument("--adjust-tabletop", action="store_true", help="利用桌面和点云修正轻微穿桌的顶抓候选")
    args = parser.parse_args()
    if args.adjust_tabletop and args.table_alignment is None:
        parser.error("--adjust-tabletop 需要 --table-alignment")
    try:
        if args.output.exists():
            raise FileExistsError(f"输出文件已存在，请选择新的路径: {args.output}")
        data = json.loads(args.point_cloud.read_text(encoding="utf-8"))
        points_world = np.asarray(data["pc"], dtype=np.float32)
        if points_world.ndim != 2 or points_world.shape[1] != 3 or not np.isfinite(points_world).all():
            raise ValueError("pc 必须是包含有限坐标的 N×3 点云")
        alignment = None
        if args.table_alignment is not None:
            alignment = json.loads(args.table_alignment.read_text(encoding="utf-8"))
            alignment = alignment.get("table_alignment", alignment)
        result = generate_grasp_pose(
            points_world, planner=args.planner, top_k=None if args.planner == "graspmoe" else 10,
            alignment=alignment, adjust_tabletop=args.adjust_tabletop,
        )
        result["point_cloud"] = str(args.point_cloud.resolve())
        if args.table_alignment is not None:
            result["table_alignment"] = str(args.table_alignment.resolve())
        payload = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (OSError, ET.ParseError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{prefix}GraspGenX：{error}\n")

    print(f"已保存 {len(result['candidates'])} 个世界系 link6 候选: {args.output.resolve()}")


if __name__ == "__main__":
    main()
