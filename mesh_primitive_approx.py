#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2
from sklearn.neighbors import NearestNeighbors

try:
    import coacd
except ImportError:
    coacd = None


EPS = 1e-8


def coacd_is_available() -> bool:
    return coacd is not None


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < EPS:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / norm


def rotation_from_basis(basis: np.ndarray) -> np.ndarray:
    rotation = np.array(basis, dtype=float)
    if np.linalg.det(rotation) < 0.0:
        rotation[:, -1] *= -1.0
    return rotation


def pca_frames(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centered = points - points.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    if cov.ndim == 0:
        cov = np.eye(3)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    box_basis = rotation_from_basis(eigvecs)
    axial_basis = rotation_from_basis(eigvecs[:, [1, 2, 0]])
    return box_basis, axial_basis


@dataclass(frozen=True)
class PrimitiveSpec:
    kind: str
    center: np.ndarray
    rotation: np.ndarray
    params: Dict[str, float]

    def _local_points(self, points: np.ndarray) -> np.ndarray:
        return (points - self.center) @ self.rotation

    def contains(self, points: np.ndarray) -> np.ndarray:
        local = self._local_points(points)

        if self.kind == "sphere":
            radius = self.params["radius"]
            return np.linalg.norm(local, axis=1) <= radius + EPS

        if self.kind == "box":
            half_extents = 0.5 * np.array(
                [self.params["size_x"], self.params["size_y"], self.params["size_z"]],
                dtype=float,
            )
            return np.all(np.abs(local) <= half_extents + EPS, axis=1)

        if self.kind == "cylinder":
            radius = self.params["radius"]
            height = self.params["height"]
            radial = np.linalg.norm(local[:, :2], axis=1)
            return (radial <= radius + EPS) & (np.abs(local[:, 2]) <= 0.5 * height + EPS)

        if self.kind == "capsule":
            radius = self.params["radius"]
            height = self.params["height"]
            capped = np.clip(local[:, 2], -0.5 * height, 0.5 * height)
            closest = np.stack([np.zeros_like(capped), np.zeros_like(capped), capped], axis=1)
            return np.linalg.norm(local - closest, axis=1) <= radius + EPS

        if self.kind == "pyramid":
            height = self.params["height"]
            half_x = 0.5 * self.params["base_x"]
            half_y = 0.5 * self.params["base_y"]
            z = local[:, 2]
            valid_z = (z >= -0.5 * height - EPS) & (z <= 0.5 * height + EPS)
            scale = np.clip((0.5 * height - z) / max(height, EPS), 0.0, 1.0)
            limit_x = half_x * scale + EPS
            limit_y = half_y * scale + EPS
            return valid_z & (np.abs(local[:, 0]) <= limit_x) & (np.abs(local[:, 1]) <= limit_y)

        if self.kind == "superquadric":
            return self.superquadric_inside_outside(local) <= 1.0 + EPS

        raise ValueError(f"Unsupported primitive kind: {self.kind}")

    def volume(self) -> float:
        if self.kind == "sphere":
            radius = self.params["radius"]
            return 4.0 * np.pi * radius**3 / 3.0

        if self.kind == "box":
            return self.params["size_x"] * self.params["size_y"] * self.params["size_z"]

        if self.kind == "cylinder":
            return np.pi * self.params["radius"] ** 2 * self.params["height"]

        if self.kind == "capsule":
            radius = self.params["radius"]
            return np.pi * radius**2 * self.params["height"] + 4.0 * np.pi * radius**3 / 3.0

        if self.kind == "pyramid":
            base = self.params["base_x"] * self.params["base_y"]
            return base * self.params["height"] / 3.0

        if self.kind == "superquadric":
            return float(abs(self.to_mesh().volume))

        raise ValueError(f"Unsupported primitive kind: {self.kind}")

    def superquadric_inside_outside(self, local: np.ndarray) -> np.ndarray:
        a1 = max(self.params["size_x"], 1e-6)
        a2 = max(self.params["size_y"], 1e-6)
        a3 = max(self.params["size_z"], 1e-6)
        e1 = max(self.params["epsilon1"], 0.05)
        e2 = max(self.params["epsilon2"], 0.05)
        x_term = np.abs(local[:, 0] / a1) ** (2.0 / e2)
        y_term = np.abs(local[:, 1] / a2) ** (2.0 / e2)
        z_term = np.abs(local[:, 2] / a3) ** (2.0 / e1)
        xy_term = (x_term + y_term) ** (e2 / e1)
        return xy_term + z_term

    def surface_distance(self, points: np.ndarray) -> np.ndarray:
        local = self._local_points(points)

        if self.kind == "sphere":
            radius = self.params["radius"]
            return np.abs(np.linalg.norm(local, axis=1) - radius)

        if self.kind == "box":
            half = 0.5 * np.array(
                [self.params["size_x"], self.params["size_y"], self.params["size_z"]],
                dtype=float,
            )
            q = np.abs(local) - half
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return np.abs(outside + inside)

        if self.kind == "cylinder":
            radius = self.params["radius"]
            height = self.params["height"]
            d = np.stack(
                [
                    np.linalg.norm(local[:, :2], axis=1) - radius,
                    np.abs(local[:, 2]) - 0.5 * height,
                ],
                axis=1,
            )
            outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
            inside = np.minimum(np.max(d, axis=1), 0.0)
            return np.abs(outside + inside)

        if self.kind == "capsule":
            radius = self.params["radius"]
            height = self.params["height"]
            capped = np.clip(local[:, 2], -0.5 * height, 0.5 * height)
            axis_points = np.stack([np.zeros_like(capped), np.zeros_like(capped), capped], axis=1)
            return np.abs(np.linalg.norm(local - axis_points, axis=1) - radius)

        if self.kind == "superquadric":
            scale = float(np.mean([self.params["size_x"], self.params["size_y"], self.params["size_z"]]))
            return np.abs(self.superquadric_inside_outside(local) - 1.0) * max(scale, 1e-6)

        raise ValueError(f"Surface distance is not implemented for primitive kind: {self.kind}")

    def to_json_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "center": self.center.tolist(),
            "rotation": self.rotation.tolist(),
            "params": {key: float(value) for key, value in self.params.items()},
            "volume": float(self.volume()),
        }

    def to_mesh(self) -> trimesh.Trimesh:
        if self.kind == "sphere":
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=self.params["radius"])
        elif self.kind == "box":
            extents = [self.params["size_x"], self.params["size_y"], self.params["size_z"]]
            mesh = trimesh.creation.box(extents=extents)
        elif self.kind == "cylinder":
            mesh = trimesh.creation.cylinder(radius=self.params["radius"], height=self.params["height"], sections=48)
        elif self.kind == "capsule":
            mesh = trimesh.creation.capsule(radius=self.params["radius"], height=self.params["height"], count=[32, 32])
        elif self.kind == "pyramid":
            mesh = make_pyramid_mesh(self.params["base_x"], self.params["base_y"], self.params["height"])
        elif self.kind == "superquadric":
            mesh = make_superquadric_mesh(
                self.params["size_x"],
                self.params["size_y"],
                self.params["size_z"],
                self.params["epsilon1"],
                self.params["epsilon2"],
            )
        else:
            raise ValueError(f"Unsupported primitive kind: {self.kind}")

        transform = np.eye(4)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.center
        mesh.apply_transform(transform)
        return mesh


def colorize_mesh(mesh: trimesh.Trimesh, rgba: Sequence[int]) -> trimesh.Trimesh:
    colored = mesh.copy()
    colored.visual.face_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(colored.faces), 1))
    return colored


def build_visualization_scene(
    original_mesh: trimesh.Trimesh,
    primitive_specs: Sequence[PrimitiveSpec],
    layout: str = "side-by-side",
) -> trimesh.Scene:
    scene = trimesh.Scene()
    original = colorize_mesh(original_mesh, [190, 190, 190, 255])
    original.apply_translation(-original.centroid)

    if layout == "overlay":
        scene.add_geometry(original, geom_name="original_mesh")
        base_offset = np.zeros(3, dtype=float)
    elif layout == "side-by-side":
        extent = max(float(original.extents[0]), float(original.extents.max()), 1e-3)
        spacing = 1.4 * extent
        left = original.copy()
        left.apply_translation([-0.5 * spacing, 0.0, 0.0])
        scene.add_geometry(left, geom_name="original_mesh")
        base_offset = np.array([0.5 * spacing, 0.0, 0.0], dtype=float)
    else:
        raise ValueError(f"Unsupported visualization layout: {layout}")

    palette = [
        [226, 74, 51, 255],
        [239, 142, 44, 255],
        [72, 144, 214, 255],
        [70, 166, 116, 255],
        [177, 92, 196, 255],
        [212, 94, 144, 255],
    ]
    approx_meshes = []
    for index, spec in enumerate(primitive_specs):
        mesh = colorize_mesh(spec.to_mesh(), palette[index % len(palette)])
        mesh.apply_translation(-original_mesh.centroid + base_offset)
        scene.add_geometry(mesh, geom_name=f"primitive_{index + 1}_{spec.kind}")
        approx_meshes.append(mesh)

    if not approx_meshes:
        empty = trimesh.creation.box(extents=[1e-3, 1e-3, 1e-3])
        empty.visual.face_colors = [255, 255, 255, 0]
        empty.apply_translation(base_offset)
        scene.add_geometry(empty, geom_name="no_primitive_selected")

    return scene


def build_detector_scene(
    original_mesh: trimesh.Trimesh,
    detector_specs: Sequence[PrimitiveSpec],
    layout: str = "side-by-side",
) -> trimesh.Scene:
    scene = trimesh.Scene()
    original = colorize_mesh(original_mesh, [190, 190, 190, 255])
    original.apply_translation(-original.centroid)

    if layout == "overlay":
        scene.add_geometry(original, geom_name="original_mesh")
        base_offset = np.zeros(3, dtype=float)
    elif layout == "side-by-side":
        extent = max(float(original.extents[0]), float(original.extents.max()), 1e-3)
        spacing = 1.4 * extent
        left = original.copy()
        left.apply_translation([-0.5 * spacing, 0.0, 0.0])
        scene.add_geometry(left, geom_name="original_mesh")
        base_offset = np.array([0.5 * spacing, 0.0, 0.0], dtype=float)
    else:
        raise ValueError(f"Unsupported detector visualization layout: {layout}")

    palette = [
        [41, 128, 185, 255],
        [39, 174, 96, 255],
        [243, 156, 18, 255],
        [192, 57, 43, 255],
        [142, 68, 173, 255],
        [22, 160, 133, 255],
    ]
    for index, spec in enumerate(detector_specs):
        mesh = colorize_mesh(spec.to_mesh(), palette[index % len(palette)])
        mesh.apply_translation(-original_mesh.centroid + base_offset)
        scene.add_geometry(mesh, geom_name=f"detector_{index + 1}_{spec.kind}")

    if not detector_specs:
        empty = trimesh.creation.box(extents=[1e-3, 1e-3, 1e-3])
        empty.visual.face_colors = [255, 255, 255, 0]
        empty.apply_translation(base_offset)
        scene.add_geometry(empty, geom_name="no_detector_primitive")

    return scene


def build_segmentation_scene(
    original_mesh: trimesh.Trimesh,
    segment_meshes: Sequence[trimesh.Trimesh],
    layout: str = "side-by-side",
) -> trimesh.Scene:
    scene = trimesh.Scene()
    original = colorize_mesh(original_mesh, [190, 190, 190, 255])
    original.apply_translation(-original.centroid)

    if layout == "overlay":
        scene.add_geometry(original, geom_name="original_mesh")
        base_offset = np.zeros(3, dtype=float)
    elif layout == "side-by-side":
        extent = max(float(original.extents[0]), float(original.extents.max()), 1e-3)
        spacing = 1.4 * extent
        left = original.copy()
        left.apply_translation([-0.5 * spacing, 0.0, 0.0])
        scene.add_geometry(left, geom_name="original_mesh")
        base_offset = np.array([0.5 * spacing, 0.0, 0.0], dtype=float)
    else:
        raise ValueError(f"Unsupported segmentation layout: {layout}")

    palette = [
        [226, 74, 51, 255],
        [239, 142, 44, 255],
        [72, 144, 214, 255],
        [70, 166, 116, 255],
        [177, 92, 196, 255],
        [212, 94, 144, 255],
        [95, 190, 189, 255],
        [205, 180, 64, 255],
    ]
    for index, mesh in enumerate(segment_meshes):
        colored = colorize_mesh(mesh, palette[index % len(palette)])
        colored.apply_translation(-original_mesh.centroid + base_offset)
        scene.add_geometry(colored, geom_name=f"segment_{index + 1:03d}")

    if not segment_meshes:
        empty = trimesh.creation.box(extents=[1e-3, 1e-3, 1e-3])
        empty.visual.face_colors = [255, 255, 255, 0]
        empty.apply_translation(base_offset)
        scene.add_geometry(empty, geom_name="no_segment_selected")

    return scene


def make_pyramid_mesh(base_x: float, base_y: float, height: float) -> trimesh.Trimesh:
    half_x = 0.5 * base_x
    half_y = 0.5 * base_y
    z0 = -0.5 * height
    z1 = 0.5 * height
    vertices = np.array(
        [
            [-half_x, -half_y, z0],
            [half_x, -half_y, z0],
            [half_x, half_y, z0],
            [-half_x, half_y, z0],
            [0.0, 0.0, z1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
        dtype=int,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def signed_power(values: np.ndarray, exponent: float) -> np.ndarray:
    return np.sign(values) * (np.abs(values) ** exponent)


def make_superquadric_mesh(
    size_x: float,
    size_y: float,
    size_z: float,
    epsilon1: float,
    epsilon2: float,
    num_eta: int = 24,
    num_omega: int = 48,
) -> trimesh.Trimesh:
    eta = np.linspace(-0.5 * np.pi, 0.5 * np.pi, num_eta)
    omega = np.linspace(-np.pi, np.pi, num_omega, endpoint=False)
    eta_grid, omega_grid = np.meshgrid(eta, omega, indexing="ij")

    cos_eta = np.cos(eta_grid)
    sin_eta = np.sin(eta_grid)
    cos_omega = np.cos(omega_grid)
    sin_omega = np.sin(omega_grid)

    x = size_x * signed_power(cos_eta, epsilon1) * signed_power(cos_omega, epsilon2)
    y = size_y * signed_power(cos_eta, epsilon1) * signed_power(sin_omega, epsilon2)
    z = size_z * signed_power(sin_eta, epsilon1)

    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    faces: List[List[int]] = []
    for i in range(num_eta - 1):
        for j in range(num_omega):
            jn = (j + 1) % num_omega
            a = i * num_omega + j
            b = i * num_omega + jn
            c = (i + 1) * num_omega + j
            d = (i + 1) * num_omega + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=int), process=True)


class OccupancyOracle:
    def __init__(self, mesh: trimesh.Trimesh, voxel_resolution: int = 64) -> None:
        self.mesh = mesh
        self.bounds = np.array(mesh.bounds, dtype=float)
        self.extents = self.bounds[1] - self.bounds[0]
        self.source = "mesh"
        self._voxel = None

        volume = float(abs(mesh.volume)) if np.isfinite(mesh.volume) else 0.0
        if (not mesh.is_watertight) or volume <= EPS:
            pitch = max(self.extents.max() / max(voxel_resolution, 1), EPS)
            self._voxel = mesh.voxelized(pitch).fill()
            self.source = "voxel"

    def contains(self, points: np.ndarray) -> np.ndarray:
        if self._voxel is not None:
            return self._voxel.is_filled(points)
        return self.mesh.contains(points)


def segment_mesh_coacd(
    mesh: trimesh.Trimesh,
    threshold: float,
    max_convex_hull: int,
    preprocess_resolution: int,
    resolution: int,
    mcts_nodes: int,
    mcts_iterations: int,
    mcts_max_depth: int,
    seed: int,
) -> List[trimesh.Trimesh]:
    if coacd is None:
        raise ImportError("coacd is not installed. Install it with `python -m pip install coacd`.")

    coacd.set_log_level("warn")
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)),
        threshold=threshold,
        max_convex_hull=max_convex_hull,
        preprocess_mode="auto",
        preprocess_resolution=preprocess_resolution,
        resolution=resolution,
        mcts_nodes=mcts_nodes,
        mcts_iterations=mcts_iterations,
        mcts_max_depth=mcts_max_depth,
        pca=False,
        merge=True,
        decimate=False,
        max_ch_vertex=256,
        extrude=False,
        extrude_margin=0.01,
        apx_mode="ch",
        seed=seed,
    )

    meshes: List[trimesh.Trimesh] = []
    for vertices, faces in parts:
        part = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
        if len(part.vertices) == 0 or len(part.faces) == 0:
            continue
        meshes.append(part)

    meshes.sort(key=lambda item: abs(float(item.volume)) if np.isfinite(item.volume) else 0.0, reverse=True)
    return meshes


def segment_fit_point_masks(
    fit_points: np.ndarray,
    segment_meshes: Sequence[trimesh.Trimesh],
) -> List[np.ndarray]:
    masks: List[np.ndarray] = []
    for part in segment_meshes:
        try:
            mask = part.contains(fit_points)
        except Exception:
            oracle = OccupancyOracle(part, voxel_resolution=48)
            mask = oracle.contains(fit_points)
        if int(mask.sum()) >= 8:
            masks.append(mask)
    return masks


def export_segment_meshes(segment_meshes: Sequence[trimesh.Trimesh], output_dir: Path) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported_paths: List[str] = []
    for index, mesh in enumerate(segment_meshes, start=1):
        path = output_dir / f"segment_{index:03d}.obj"
        mesh.export(path)
        exported_paths.append(str(path))
    return exported_paths


def default_output_dir(input_path: Path) -> Path:
    return Path.cwd() / "output" / input_path.stem


def resolve_output_paths(args: argparse.Namespace) -> Dict[str, Path | None]:
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.mesh)
    output_dir.mkdir(parents=True, exist_ok=True)

    def in_output_dir(path: Path | None, default_name: str) -> Path:
        return output_dir / (path.name if path is not None else default_name)

    paths: Dict[str, Path | None] = {
        "output_dir": output_dir,
        "json_path": in_output_dir(args.export_json, "result.json"),
        "mesh_path": in_output_dir(args.export_mesh, "approx.obj"),
        "visualization_obj_path": in_output_dir(args.export_visualization_obj, "visualize.obj"),
        "detector_visualization_obj_path": None,
        "segments_dir": None,
        "segmentation_obj_path": None,
    }

    if args.detector == "ransac":
        paths["detector_visualization_obj_path"] = in_output_dir(args.export_detector_visualization_obj, "detector.obj")
    if args.segmenter == "coacd":
        paths["segments_dir"] = output_dir / ((args.export_segments_dir.name) if args.export_segments_dir is not None else "segments")
        paths["segmentation_obj_path"] = in_output_dir(args.export_segmentation_obj, "segmentation.obj")

    return paths


def sample_occupancy(
    oracle: OccupancyOracle,
    num_points: int,
    rng: np.random.Generator,
    padding: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    low = oracle.bounds[0] - oracle.extents * padding - 1e-4
    high = oracle.bounds[1] + oracle.extents * padding + 1e-4
    points = rng.uniform(low=low, high=high, size=(num_points, 3))
    inside = oracle.contains(points)
    bbox_volume = float(np.prod(high - low))
    return points, inside, np.stack([low, high]), bbox_volume


def sample_inside_points(
    oracle: OccupancyOracle,
    num_points: int,
    rng: np.random.Generator,
    padding: float,
) -> np.ndarray:
    if num_points <= 0:
        return np.zeros((0, 3), dtype=float)

    accepted: List[np.ndarray] = []
    attempts = 0
    batch = max(num_points * 2, 2048)
    low = oracle.bounds[0] - oracle.extents * padding - 1e-4
    high = oracle.bounds[1] + oracle.extents * padding + 1e-4

    while sum(chunk.shape[0] for chunk in accepted) < num_points and attempts < 50:
        points = rng.uniform(low=low, high=high, size=(batch, 3))
        inside = oracle.contains(points)
        if inside.any():
            accepted.append(points[inside])
        attempts += 1

    if not accepted:
        raise RuntimeError("Failed to sample any occupied points from the mesh volume.")

    stacked = np.concatenate(accepted, axis=0)
    rng.shuffle(stacked)
    return stacked[:num_points]


def sample_surface_points(mesh: trimesh.Trimesh, num_points: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    if num_points <= 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)
    points, face_index = trimesh.sample.sample_surface(mesh, num_points, seed=rng)
    normals = np.asarray(mesh.face_normals[np.asarray(face_index, dtype=int)], dtype=float)
    return np.asarray(points, dtype=float), normals


def robust_extent(values: np.ndarray, lower_q: float = 0.02, upper_q: float = 0.98) -> Tuple[float, float]:
    lo = float(np.quantile(values, lower_q))
    hi = float(np.quantile(values, upper_q))
    if hi - lo < EPS:
        center = 0.5 * (hi + lo)
        return center, 2e-3
    return 0.5 * (hi + lo), hi - lo


def fit_sphere_candidates(points: np.ndarray, sample_mode: str) -> List[PrimitiveSpec]:
    center = points.mean(axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    candidates = []
    if sample_mode == "volume":
        quantiles = (0.55, 0.75, 0.9, 0.97)
        scale_fn = lambda q, value: value / max(q ** (1.0 / 3.0), EPS)
        scales = (0.4, 0.6, 0.8, 1.0)
    elif sample_mode == "surface":
        quantiles = (0.5, 0.75, 0.9, 0.97)
        scale_fn = lambda q, value: value
        scales = (0.9, 1.0, 1.08)
    else:
        raise ValueError(f"Unsupported sample mode: {sample_mode}")

    for q in quantiles:
        radius = max(float(scale_fn(q, np.quantile(distances, q))), 1e-3)
        for scale in scales:
            candidates.append(
                PrimitiveSpec(
                    kind="sphere",
                    center=center,
                    rotation=np.eye(3),
                    params={"radius": radius * scale},
                )
            )
    return candidates


def fit_box_candidates(points: np.ndarray, sample_mode: str) -> List[PrimitiveSpec]:
    box_basis, _ = pca_frames(points)
    center = points.mean(axis=0)
    local = (points - center) @ box_basis
    local_center = []
    extents = []
    for axis in range(3):
        axis_center, axis_extent = robust_extent(local[:, axis])
        local_center.append(axis_center)
        extents.append(axis_extent)

    world_center = center + np.dot(np.array(local_center), box_basis.T)
    extents = np.maximum(np.array(extents, dtype=float), 1e-3)
    if sample_mode == "volume":
        extents = extents / 0.96
        scales = (0.2, 0.35, 0.5, 0.7, 0.85, 1.0, 1.15)
    elif sample_mode == "surface":
        extents = extents / 0.98
        scales = (0.94, 1.0, 1.06, 1.12)
    else:
        raise ValueError(f"Unsupported sample mode: {sample_mode}")
    variants = []
    for scale in scales:
        dims = extents * scale
        variants.append(
            PrimitiveSpec(
                kind="box",
                center=world_center,
                rotation=box_basis,
                params={
                    "size_x": float(dims[0]),
                    "size_y": float(dims[1]),
                    "size_z": float(dims[2]),
                },
            )
        )
    return variants


def fit_axial_candidates(points: np.ndarray, kind: str, sample_mode: str) -> List[PrimitiveSpec]:
    _, axial_basis = pca_frames(points)
    center = points.mean(axis=0)
    local = (points - center) @ axial_basis

    local_z_center, raw_height = robust_extent(local[:, 2])
    centered_z = np.abs(local[:, 2] - local_z_center)
    radial = np.linalg.norm(local[:, :2], axis=1)
    center_local = np.array([0.0, 0.0, local_z_center], dtype=float)
    world_center = center + np.dot(center_local, axial_basis.T)

    if sample_mode == "volume":
        total_heights = [
            max(raw_height / 0.96, 1e-3),
            max(2.0 * float(np.quantile(centered_z, 0.98)), 1e-3),
            max(2.0 * float(np.max(centered_z)) * 1.02, 1e-3),
        ]
        radial_bases = [
            max(float(np.quantile(radial, radial_q) / max(np.sqrt(radial_q), EPS)), 1e-3)
            for radial_q in (0.7, 0.85, 0.95)
        ]
        radial_bases.extend(
            [
                max(float(np.quantile(radial, 0.98)), 1e-3),
                max(float(np.max(radial)) * 1.01, 1e-3),
            ]
        )
        radial_scales = (0.25, 0.4, 0.55, 0.7, 0.9, 1.0, 1.12)
        height_scales = (0.35, 0.5, 0.7, 0.9, 1.0, 1.1)
    elif sample_mode == "surface":
        total_heights = [
            max(raw_height, 1e-3),
            max(2.0 * float(np.quantile(centered_z, 0.98)), 1e-3),
            max(2.0 * float(np.max(centered_z)) * 1.01, 1e-3),
        ]
        radial_bases = [
            max(float(np.quantile(radial, radial_q)), 1e-3)
            for radial_q in (0.7, 0.9, 0.98)
        ]
        radial_bases.append(max(float(np.max(radial)) * 1.01, 1e-3))
        radial_scales = (0.9, 1.0, 1.08)
        height_scales = (0.9, 1.0, 1.08)
    else:
        raise ValueError(f"Unsupported sample mode: {sample_mode}")

    specs = []
    for radial_base in radial_bases:
        for radial_scale in radial_scales:
            radius = max(radial_base * radial_scale, 1e-3)
            if kind == "cylinder":
                for total_height in total_heights:
                    for height_scale in height_scales:
                        height = max(total_height * height_scale, 1e-3)
                        specs.append(
                            PrimitiveSpec(
                                kind="cylinder",
                                center=world_center,
                                rotation=axial_basis,
                                params={"radius": radius, "height": height},
                            )
                        )
            elif kind == "capsule":
                for total_height in total_heights:
                    cylinder_height = max(total_height - 2.0 * radius, 0.0)
                    specs.append(
                        PrimitiveSpec(
                            kind="capsule",
                            center=world_center,
                            rotation=axial_basis,
                            params={"radius": radius, "height": cylinder_height},
                        )
                    )
            elif kind == "pyramid":
                local_center_x, base_x = robust_extent(local[:, 0])
                local_center_y, base_y = robust_extent(local[:, 1])
                shifted_center = center + np.dot(np.array([local_center_x, local_center_y, local_z_center]), axial_basis.T)
                specs.append(
                    PrimitiveSpec(
                        kind="pyramid",
                        center=shifted_center,
                        rotation=axial_basis,
                        params={
                            "base_x": max(((base_x / 0.96) if sample_mode == "volume" else base_x) * radial_scale, 1e-3),
                            "base_y": max(((base_y / 0.96) if sample_mode == "volume" else base_y) * radial_scale, 1e-3),
                            "height": max(max(total_heights) * 1.08, 1e-3),
                        },
                    )
                )
            else:
                raise ValueError(f"Unsupported axial primitive kind: {kind}")

    return specs


def fit_superquadric_candidates(points: np.ndarray, sample_mode: str) -> List[PrimitiveSpec]:
    box_basis, _ = pca_frames(points)
    center = points.mean(axis=0)
    local = (points - center) @ box_basis

    local_center = []
    extents = []
    for axis in range(3):
        axis_center, axis_extent = robust_extent(local[:, axis])
        local_center.append(axis_center)
        extents.append(max(0.5 * axis_extent, 1e-3))

    if sample_mode == "volume":
        scale_variants = (0.85, 1.0, 1.15)
    elif sample_mode == "surface":
        scale_variants = (0.95, 1.0, 1.08)
    else:
        raise ValueError(f"Unsupported sample mode: {sample_mode}")

    epsilon_variants = [
        (1.0, 1.0),   # ellipsoid / sphere-like
        (0.5, 0.5),   # boxier
        (0.25, 0.25), # very boxy
        (0.4, 1.0),   # cylinder-ish along z
        (1.0, 0.4),   # pinched equator
        (0.7, 0.35),
    ]

    world_center = center + np.dot(np.array(local_center), box_basis.T)
    candidates: List[PrimitiveSpec] = []
    for scale in scale_variants:
        sizes = np.maximum(np.array(extents, dtype=float) * scale, 1e-3)
        for epsilon1, epsilon2 in epsilon_variants:
            candidates.append(
                PrimitiveSpec(
                    kind="superquadric",
                    center=world_center,
                    rotation=box_basis,
                    params={
                        "size_x": float(sizes[0]),
                        "size_y": float(sizes[1]),
                        "size_z": float(sizes[2]),
                        "epsilon1": float(epsilon1),
                        "epsilon2": float(epsilon2),
                    },
                )
            )
    return candidates


def fit_candidates(points: np.ndarray, primitive_kinds: Sequence[str], sample_mode: str = "volume") -> List[PrimitiveSpec]:
    if points.shape[0] < 8:
        return []

    all_candidates: List[PrimitiveSpec] = []
    for kind in primitive_kinds:
        if kind == "sphere":
            all_candidates.extend(fit_sphere_candidates(points, sample_mode))
        elif kind == "box":
            all_candidates.extend(fit_box_candidates(points, sample_mode))
        elif kind == "cylinder":
            all_candidates.extend(fit_axial_candidates(points, "cylinder", sample_mode))
        elif kind == "capsule":
            all_candidates.extend(fit_axial_candidates(points, "capsule", sample_mode))
        elif kind == "pyramid":
            all_candidates.extend(fit_axial_candidates(points, "pyramid", sample_mode))
        elif kind == "superquadric":
            all_candidates.extend(fit_superquadric_candidates(points, sample_mode))
        else:
            raise ValueError(f"Unsupported primitive kind: {kind}")
    return all_candidates


def symmetric_difference_cost(target_inside: np.ndarray, approx_inside: np.ndarray) -> float:
    return float(np.mean(np.logical_xor(target_inside, approx_inside)))


def occupancy_metrics(
    target_inside: np.ndarray,
    approx_inside: np.ndarray,
    bbox_volume: float,
    target_volume_estimate: float,
) -> Dict[str, float]:
    intersection = np.logical_and(target_inside, approx_inside).sum()
    union = np.logical_or(target_inside, approx_inside).sum()
    target_count = max(int(target_inside.sum()), 1)
    approx_count = max(int(approx_inside.sum()), 1)
    xor_ratio = symmetric_difference_cost(target_inside, approx_inside)
    xor_volume = xor_ratio * bbox_volume

    return {
        "symmetric_difference_ratio": xor_ratio,
        "symmetric_difference_volume": xor_volume,
        "relative_volume_error": float(xor_volume / max(target_volume_estimate, EPS)),
        "iou": float(intersection / max(union, 1)),
        "precision": float(intersection / approx_count),
        "recall": float(intersection / target_count),
    }


def build_ransac_subsets(
    points: np.ndarray,
    rng: np.random.Generator,
    local_iterations: int,
    global_iterations: int,
    patch_size: int,
) -> List[np.ndarray]:
    if points.shape[0] < 8:
        return []

    subsets: List[np.ndarray] = []
    points = np.asarray(points, dtype=float)
    local_k = min(max(patch_size, 8), points.shape[0])
    if local_iterations > 0 and local_k >= 8:
        nn = NearestNeighbors(n_neighbors=local_k)
        nn.fit(points)
        seeds = rng.integers(0, points.shape[0], size=local_iterations)
        for seed in seeds:
            idx = nn.kneighbors(points[seed][None, :], return_distance=False)[0]
            subsets.append(points[idx])

    global_k = min(max(patch_size * 2, 12), points.shape[0])
    if global_iterations > 0 and global_k >= 8:
        for _ in range(global_iterations):
            idx = rng.choice(points.shape[0], size=global_k, replace=False)
            subsets.append(points[idx])

    subsets.append(points)
    return subsets


def ransac_candidate_specs(
    surface_points: np.ndarray,
    primitive_kinds: Sequence[str],
    rng: np.random.Generator,
    local_iterations: int,
    global_iterations: int,
    patch_size: int,
) -> List[PrimitiveSpec]:
    effective_kinds = [kind for kind in primitive_kinds if kind != "pyramid"]
    subsets = build_ransac_subsets(surface_points, rng, local_iterations, global_iterations, patch_size)
    candidates: List[PrimitiveSpec] = []
    for subset in subsets:
        candidates.extend(fit_candidates(subset, effective_kinds, sample_mode="surface"))
    return candidates


def cluster_residual_points(
    points: np.ndarray,
    rng: np.random.Generator,
    max_clusters: int,
    min_cluster_size: int,
) -> List[np.ndarray]:
    subsets = [points]
    if points.shape[0] < min_cluster_size * 2:
        return subsets

    max_k = min(max_clusters, max(points.shape[0] // min_cluster_size, 1))
    if max_k <= 1:
        return subsets

    for k in range(2, max_k + 1):
        try:
            centroids, labels = kmeans2(points, k, minit="points", iter=20, seed=rng)
        except Exception:
            continue
        del centroids
        for idx in range(k):
            cluster = points[labels == idx]
            if cluster.shape[0] >= min_cluster_size:
                subsets.append(cluster)

    return subsets


def approximate_mesh(
    mesh: trimesh.Trimesh,
    primitive_kinds: Sequence[str],
    max_primitives: int,
    sample_points: int,
    inside_points: int,
    cluster_budget: int,
    min_improvement: float,
    seed: int,
    padding: float,
    voxel_resolution: int,
    surface_samples: int | None = None,
    first_step_tolerance: float = 0.0,
    detector: str = "cluster",
    ransac_local_iterations: int = 32,
    ransac_global_iterations: int = 24,
    ransac_patch_size: int = 48,
    ransac_distance_threshold: float = 0.03,
    segmenter: str = "none",
    coacd_threshold: float = 0.05,
    coacd_max_convex_hull: int = 8,
    coacd_resolution: int = 2000,
    coacd_preprocess_resolution: int = 50,
    coacd_mcts_nodes: int = 20,
    coacd_mcts_iterations: int = 150,
    coacd_mcts_max_depth: int = 3,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    if surface_samples is None:
        surface_samples = max(inside_points, 4096)
    oracle = OccupancyOracle(mesh, voxel_resolution=voxel_resolution)
    eval_points, target_inside, padded_bounds, bbox_volume = sample_occupancy(
        oracle=oracle,
        num_points=sample_points,
        rng=rng,
        padding=padding,
    )
    fit_points = sample_inside_points(
        oracle=oracle,
        num_points=inside_points,
        rng=rng,
        padding=padding,
    )
    surface_points, _surface_normals = sample_surface_points(mesh, surface_samples, rng)
    del _surface_normals

    selected: List[PrimitiveSpec] = []
    detector_specs: List[PrimitiveSpec] = []
    approx_inside = np.zeros(sample_points, dtype=bool)
    fit_approx_inside = np.zeros(inside_points, dtype=bool)
    surface_approx_mask = np.zeros(surface_samples, dtype=bool)
    history: List[Dict[str, float]] = []
    segmentation_info: Dict[str, object] = {"backend": segmenter, "segment_count": 0}
    segmentation_masks: List[np.ndarray] = []
    segment_meshes: List[trimesh.Trimesh] = []

    if segmenter == "coacd":
        segment_meshes = segment_mesh_coacd(
            mesh=mesh,
            threshold=coacd_threshold,
            max_convex_hull=coacd_max_convex_hull,
            preprocess_resolution=coacd_preprocess_resolution,
            resolution=coacd_resolution,
            mcts_nodes=coacd_mcts_nodes,
            mcts_iterations=coacd_mcts_iterations,
            mcts_max_depth=coacd_mcts_max_depth,
            seed=seed,
        )
        segmentation_masks = segment_fit_point_masks(fit_points, segment_meshes)
        segmentation_info["segment_count"] = len(segmentation_masks)
    elif segmenter != "none":
        raise ValueError(f"Unsupported segmenter: {segmenter}")

    target_volume_est = float(target_inside.mean() * bbox_volume)

    for step in range(max_primitives):
        residual_mask = target_inside & ~approx_inside
        residual_fit_mask = ~fit_approx_inside
        residual_fit_points = fit_points[residual_fit_mask]
        if residual_mask.sum() == 0 or residual_fit_points.shape[0] < 8:
            break

        current_cost = symmetric_difference_cost(target_inside, approx_inside)
        best_spec = None
        best_inside = None
        best_cost = current_cost
        fallback_spec = None
        fallback_inside = None
        fallback_cost = None
        candidates: List[PrimitiveSpec] = []
        best_detector_spec = None
        best_detector_support = -1

        if detector == "cluster":
            subsets: List[np.ndarray] = []
            for mask in segmentation_masks:
                subset = fit_points[residual_fit_mask & mask]
                if subset.shape[0] >= 8:
                    subsets.append(subset)

            subsets.extend(
                cluster_residual_points(
                    residual_fit_points,
                    rng=rng,
                    max_clusters=cluster_budget,
                    min_cluster_size=max(inside_points // (cluster_budget * 4), 24),
                )
            )

            for subset in subsets:
                candidates.extend(fit_candidates(subset, primitive_kinds, sample_mode="volume"))
        elif detector == "ransac":
            residual_surface_points = surface_points[~surface_approx_mask]
            if residual_surface_points.shape[0] < 8:
                break

            candidates.extend(
                ransac_candidate_specs(
                    residual_surface_points,
                    primitive_kinds=primitive_kinds,
                    rng=rng,
                    local_iterations=ransac_local_iterations,
                    global_iterations=ransac_global_iterations,
                    patch_size=ransac_patch_size,
                )
            )
        else:
            raise ValueError(f"Unsupported detector backend: {detector}")

        for candidate in candidates:
            if detector == "ransac":
                try:
                    surface_error = candidate.surface_distance(surface_points)
                except ValueError:
                    continue
                candidate_surface_inliers = surface_error <= (ransac_distance_threshold * max(oracle.extents.max(), EPS))
                uncovered_support = int(np.logical_and(candidate_surface_inliers, ~surface_approx_mask).sum())
                if uncovered_support > best_detector_support:
                    best_detector_support = uncovered_support
                    best_detector_spec = candidate
                if uncovered_support < max(ransac_patch_size // 3, 12):
                    continue

            candidate_inside = candidate.contains(eval_points)
            union_inside = approx_inside | candidate_inside
            candidate_cost = symmetric_difference_cost(target_inside, union_inside)
            if fallback_cost is None or candidate_cost < fallback_cost:
                fallback_cost = candidate_cost
                fallback_spec = candidate
                fallback_inside = union_inside
            if candidate_cost + 1e-6 < best_cost:
                best_cost = candidate_cost
                best_spec = candidate
                best_inside = union_inside

        improvement = current_cost - best_cost
        if best_spec is None and step == 0 and fallback_spec is not None and fallback_cost <= current_cost + first_step_tolerance:
            best_spec = fallback_spec
            best_inside = fallback_inside
            best_cost = fallback_cost
            improvement = current_cost - best_cost

        if detector == "ransac" and best_detector_spec is not None:
            detector_specs.append(best_detector_spec)

        if best_spec is None:
            break

        # Thin or open meshes may need a slightly-worse first primitive as a seed
        # before later primitives can reduce the global volumetric XOR.
        if improvement < min_improvement and not (step == 0 and best_cost <= current_cost + first_step_tolerance):
            break

        selected.append(best_spec)
        approx_inside = best_inside
        fit_approx_inside |= best_spec.contains(fit_points)
        if detector == "ransac":
            try:
                surface_error = best_spec.surface_distance(surface_points)
                surface_approx_mask |= surface_error <= (ransac_distance_threshold * max(oracle.extents.max(), EPS))
            except ValueError:
                pass
        metrics = occupancy_metrics(target_inside, approx_inside, bbox_volume, target_volume_est)
        metrics["step"] = float(step + 1)
        metrics["primitive_volume"] = float(best_spec.volume())
        history.append(metrics)

    metrics = occupancy_metrics(target_inside, approx_inside, bbox_volume, target_volume_est)

    return {
        "oracle_source": oracle.source,
        "bounds": padded_bounds.tolist(),
        "bbox_volume": bbox_volume,
        "target_volume_estimate": target_volume_est,
        "detector": detector,
        "primitive_count": len(selected),
        "detector_primitive_count": len(detector_specs),
        "segmentation": segmentation_info,
        "metrics": metrics,
        "history": history,
        "primitives": [spec.to_json_dict() for spec in selected],
        "selected_specs": selected,
        "detector_primitives": [spec.to_json_dict() for spec in detector_specs],
        "detector_specs": detector_specs,
        "segment_meshes": segment_meshes,
    }


def export_results(
    input_mesh: trimesh.Trimesh,
    result: Dict[str, object],
    json_path: Path | None,
    mesh_path: Path | None,
    detector_visualization_obj_path: Path | None,
    detector_visualize_layout: str,
    visualization_obj_path: Path | None,
    visualize_layout: str,
    segments_dir: Path | None,
    segmentation_obj_path: Path | None,
    segmentation_layout: str,
) -> None:
    serializable = {
        key: value
        for key, value in result.items()
        if key not in {"selected_specs", "detector_specs", "segment_meshes"}
    }
    if json_path is not None:
        json_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    if mesh_path is not None:
        meshes = [spec.to_mesh() for spec in result["selected_specs"]]
        if not meshes:
            if mesh_path.suffix.lower() == ".obj":
                mesh_path.write_text("# No primitives selected for the approximation mesh.\n", encoding="utf-8")
        else:
            combined = trimesh.util.concatenate(meshes)
            combined.export(mesh_path)

    if detector_visualization_obj_path is not None:
        scene = build_detector_scene(
            original_mesh=input_mesh,
            detector_specs=result["detector_specs"],
            layout=detector_visualize_layout,
        )
        scene.export(detector_visualization_obj_path)

    if visualization_obj_path is not None:
        scene = build_visualization_scene(
            original_mesh=input_mesh,
            primitive_specs=result["selected_specs"],
            layout=visualize_layout,
        )
        scene.export(visualization_obj_path)

    if segments_dir is not None:
        export_segment_meshes(result["segment_meshes"], segments_dir)

    if segmentation_obj_path is not None:
        scene = build_segmentation_scene(
            original_mesh=input_mesh,
            segment_meshes=result["segment_meshes"],
            layout=segmentation_layout,
        )
        scene.export(segmentation_obj_path)


def format_summary(result: Dict[str, object]) -> str:
    lines = [
        f"output_dir={result['output_dir']}",
        f"oracle_source={result['oracle_source']}",
        f"detector={result['detector']}",
        f"detector_primitive_count={result['detector_primitive_count']}",
        f"segmenter={result['segmentation']['backend']}",
        f"segment_count={result['segmentation']['segment_count']}",
        f"primitive_count={result['primitive_count']}",
    ]
    if result["primitive_count"] == 0:
        lines.append("note=no primitive improved volumetric xor; try --first-step-tolerance 0.01 for thin or open meshes")
    metrics = result["metrics"]
    lines.extend(
        [
            f"symmetric_difference_ratio={metrics['symmetric_difference_ratio']:.6f}",
            f"symmetric_difference_volume={metrics['symmetric_difference_volume']:.6f}",
            f"relative_volume_error={metrics['relative_volume_error']:.6f}",
            f"iou={metrics['iou']:.6f}",
            f"precision={metrics['precision']:.6f}",
            f"recall={metrics['recall']:.6f}",
            f"target_volume_estimate={result['target_volume_estimate']:.6f}",
        ]
    )
    for index, primitive in enumerate(result["primitives"], start=1):
        params = ", ".join(f"{k}={v:.4f}" for k, v in primitive["params"].items())
        lines.append(f"[{index}] {primitive['kind']} center={np.round(primitive['center'], 4).tolist()} {params}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Approximate a 3D mesh with a small set of geometric primitives.")
    parser.add_argument("mesh", type=Path, help="Input mesh path, e.g. OBJ/STL/PLY/GLB.")
    parser.add_argument("--max-primitives", type=int, default=4, help="Maximum number of primitives to use.")
    parser.add_argument(
        "--primitive",
        nargs="+",
        default=["sphere", "box", "cylinder", "capsule", "pyramid", "superquadric"],
        choices=["sphere", "box", "cylinder", "capsule", "pyramid", "superquadric"],
        help="Primitive families that may be selected.",
    )
    parser.add_argument("--samples", type=int, default=12000, help="Monte Carlo samples used for global cost evaluation.")
    parser.add_argument("--inside-samples", type=int, default=5000, help="Occupied points used to fit primitives.")
    parser.add_argument("--surface-samples", type=int, default=5000, help="Surface samples used by RANSAC-style primitive detection.")
    parser.add_argument("--cluster-budget", type=int, default=4, help="How many residual clusters to explore per iteration.")
    parser.add_argument(
        "--detector",
        choices=["cluster", "ransac"],
        default="cluster",
        help="Primitive proposal backend. `ransac` follows an Efficient-RANSAC-style surface detection flow.",
    )
    parser.add_argument("--ransac-local-iterations", type=int, default=32, help="Number of local RANSAC patch proposals per step.")
    parser.add_argument("--ransac-global-iterations", type=int, default=24, help="Number of global RANSAC proposals per step.")
    parser.add_argument("--ransac-patch-size", type=int, default=48, help="Number of surface points used per RANSAC patch.")
    parser.add_argument(
        "--ransac-distance-threshold",
        type=float,
        default=0.03,
        help="Relative surface inlier threshold for RANSAC, expressed as a fraction of the max bbox extent.",
    )
    parser.add_argument(
        "--segmenter",
        choices=["none", "coacd"],
        default="none",
        help="Optional segmentation backend used to propose mesh parts before primitive fitting.",
    )
    parser.add_argument("--coacd-threshold", type=float, default=0.05, help="CoACD concavity threshold.")
    parser.add_argument("--coacd-max-convex-hull", type=int, default=8, help="Maximum number of CoACD convex parts.")
    parser.add_argument("--coacd-resolution", type=int, default=2000, help="CoACD sampling resolution.")
    parser.add_argument(
        "--coacd-preprocess-resolution",
        type=int,
        default=50,
        help="CoACD preprocessing resolution.",
    )
    parser.add_argument("--coacd-mcts-nodes", type=int, default=20, help="CoACD MCTS nodes.")
    parser.add_argument("--coacd-mcts-iterations", type=int, default=150, help="CoACD MCTS iterations.")
    parser.add_argument("--coacd-mcts-max-depth", type=int, default=3, help="CoACD MCTS max depth.")
    parser.add_argument("--min-improvement", type=float, default=0.003, help="Stop if the next primitive improves cost less than this.")
    parser.add_argument("--padding", type=float, default=0.08, help="Relative padding added around the mesh bounding box.")
    parser.add_argument("--voxel-resolution", type=int, default=64, help="Voxel grid resolution for non-watertight fallback.")
    parser.add_argument(
        "--first-step-tolerance",
        type=float,
        default=0.0,
        help="Allow the first primitive to be slightly worse than the empty approximation by this amount.",
    )
    parser.add_argument(
        "--max-relative-volume-error",
        type=float,
        default=None,
        help="If set, require symmetric-difference volume / target volume to stay below this threshold, e.g. 0.10.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to ./output/<input_stem>. All generated files are written here.",
    )
    parser.add_argument("--export-json", type=Path, help="Optional filename override for the JSON report, still written under --output-dir.")
    parser.add_argument("--export-mesh", type=Path, help="Optional filename override for the approximation mesh, still written under --output-dir.")
    parser.add_argument(
        "--export-detector-visualization-obj",
        type=Path,
        help="Optional filename override for detector visualization OBJ, still written under --output-dir.",
    )
    parser.add_argument(
        "--export-segments-dir",
        type=Path,
        help="Optional directory name override for segmentation meshes, still created under --output-dir.",
    )
    parser.add_argument(
        "--export-segmentation-obj",
        type=Path,
        help="Optional filename override for segmentation visualization OBJ, still written under --output-dir.",
    )
    parser.add_argument(
        "--export-visualization-obj",
        type=Path,
        help="Optional filename override for the final visualization OBJ, still written under --output-dir.",
    )
    parser.add_argument(
        "--visualize-layout",
        choices=["side-by-side", "overlay"],
        default="side-by-side",
        help="Layout used by --export-visualization-obj.",
    )
    parser.add_argument(
        "--detector-visualize-layout",
        choices=["side-by-side", "overlay"],
        default="side-by-side",
        help="Layout used by --export-detector-visualization-obj.",
    )
    parser.add_argument(
        "--segmentation-layout",
        choices=["side-by-side", "overlay"],
        default="side-by-side",
        help="Layout used by --export-segmentation-obj.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.segmenter == "coacd":
        if not 0.01 <= args.coacd_threshold <= 1.0:
            raise SystemExit(
                f"Invalid --coacd-threshold {args.coacd_threshold:g}: CoACD requires a value in [0.01, 1.0]."
            )


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No mesh geometry found in scene: {path}")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Failed to load mesh from {path}")

    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    if hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()
    try:
        mesh.process(validate=True)
    except ModuleNotFoundError as exc:
        if exc.name != "networkx":
            raise
        # Some environments don't have trimesh's optional graph dependency.
        # Fall back to a lighter cleanup path instead of failing hard.
        mesh.process(validate=False)
        if hasattr(mesh, "fix_normals"):
            try:
                mesh.fix_normals()
            except ModuleNotFoundError:
                pass
    return mesh


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.segmenter == "coacd" and not coacd_is_available():
        raise ImportError("`--segmenter coacd` requires the `coacd` package. Install it with `python -m pip install coacd`.")
    mesh = load_mesh(args.mesh)
    output_paths = resolve_output_paths(args)
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=args.primitive,
        max_primitives=args.max_primitives,
        sample_points=args.samples,
        inside_points=args.inside_samples,
        surface_samples=args.surface_samples,
        cluster_budget=args.cluster_budget,
        min_improvement=args.min_improvement,
        seed=args.seed,
        padding=args.padding,
        voxel_resolution=args.voxel_resolution,
        first_step_tolerance=args.first_step_tolerance,
        detector=args.detector,
        ransac_local_iterations=args.ransac_local_iterations,
        ransac_global_iterations=args.ransac_global_iterations,
        ransac_patch_size=args.ransac_patch_size,
        ransac_distance_threshold=args.ransac_distance_threshold,
        segmenter=args.segmenter,
        coacd_threshold=args.coacd_threshold,
        coacd_max_convex_hull=args.coacd_max_convex_hull,
        coacd_resolution=args.coacd_resolution,
        coacd_preprocess_resolution=args.coacd_preprocess_resolution,
        coacd_mcts_nodes=args.coacd_mcts_nodes,
        coacd_mcts_iterations=args.coacd_mcts_iterations,
        coacd_mcts_max_depth=args.coacd_mcts_max_depth,
    )
    result["output_dir"] = str(output_paths["output_dir"])
    export_results(
        mesh,
        result,
        output_paths["json_path"],
        output_paths["mesh_path"],
        output_paths["detector_visualization_obj_path"],
        args.detector_visualize_layout,
        output_paths["visualization_obj_path"],
        args.visualize_layout,
        output_paths["segments_dir"],
        output_paths["segmentation_obj_path"],
        args.segmentation_layout,
    )
    print(format_summary(result))
    if args.max_relative_volume_error is not None:
        actual = result["metrics"]["relative_volume_error"]
        if actual > args.max_relative_volume_error + 1e-9:
            raise SystemExit(
                f"Failed to satisfy max relative volume error: got {actual:.6f}, required <= {args.max_relative_volume_error:.6f}"
            )


if __name__ == "__main__":
    main()
