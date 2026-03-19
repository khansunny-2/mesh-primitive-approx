from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

from mesh_primitive_approx import (
    PrimitiveSpec,
    approximate_mesh,
    build_detector_scene,
    build_segmentation_scene,
    build_visualization_scene,
    coacd_is_available,
    export_segment_meshes,
    validate_args,
    resolve_output_paths,
)


def test_capsule_contains_matches_expected_geometry() -> None:
    capsule = PrimitiveSpec(
        kind="capsule",
        center=np.zeros(3),
        rotation=np.eye(3),
        params={"radius": 0.5, "height": 1.0},
    )
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.99],
            [0.49, 0.0, 0.0],
            [0.0, 0.0, 1.1],
            [0.6, 0.0, 0.0],
            [0.51, 0.0, 0.75],
        ]
    )
    expected = np.array([True, True, True, False, False, False])
    assert np.array_equal(capsule.contains(points), expected)


def test_box_mesh_is_fit_by_single_box() -> None:
    mesh = trimesh.creation.box(extents=[1.6, 0.7, 0.5])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["box", "sphere", "cylinder", "capsule", "pyramid"],
        max_primitives=2,
        sample_points=5000,
        inside_points=2500,
        cluster_budget=3,
        min_improvement=0.002,
        seed=1,
        padding=0.08,
        voxel_resolution=48,
    )

    assert result["primitive_count"] >= 1
    assert result["primitives"][0]["kind"] == "box"
    assert result["metrics"]["iou"] > 0.94


def test_capsule_mesh_is_fit_by_single_capsule() -> None:
    mesh = trimesh.creation.capsule(radius=0.35, height=1.1, count=[16, 16])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["capsule"],
        max_primitives=1,
        sample_points=6000,
        inside_points=3000,
        cluster_budget=2,
        min_improvement=0.002,
        seed=2,
        padding=0.08,
        voxel_resolution=48,
    )

    assert result["primitive_count"] == 1
    assert result["primitives"][0]["kind"] == "capsule"
    assert result["metrics"]["iou"] > 0.94


def test_visualization_scene_can_export_obj(tmp_path: Path) -> None:
    mesh = trimesh.creation.box(extents=[1.0, 0.8, 0.6])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["box"],
        max_primitives=1,
        sample_points=2500,
        inside_points=1500,
        cluster_budget=2,
        min_improvement=0.002,
        seed=3,
        padding=0.08,
        voxel_resolution=32,
    )

    scene = build_visualization_scene(mesh, result["selected_specs"], layout="side-by-side")
    out_path = tmp_path / "visualization.obj"
    scene.export(out_path)

    text = out_path.read_text(encoding="utf-8")
    assert "o original_mesh" in text
    assert "o primitive_1_box" in text


def test_coacd_segmenter_smoke() -> None:
    if not coacd_is_available():
        return

    mesh = trimesh.creation.box(extents=[1.0, 0.8, 0.6])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["box"],
        max_primitives=1,
        sample_points=2500,
        inside_points=1500,
        cluster_budget=2,
        min_improvement=0.002,
        seed=3,
        padding=0.08,
        voxel_resolution=32,
        segmenter="coacd",
        coacd_max_convex_hull=4,
        coacd_resolution=1000,
        coacd_mcts_iterations=80,
    )

    assert result["segmentation"]["backend"] == "coacd"
    assert result["segmentation"]["segment_count"] >= 1


def test_segmentation_export_obj_files(tmp_path: Path) -> None:
    segment_a = trimesh.creation.box(extents=[1.0, 0.5, 0.4])
    segment_b = trimesh.creation.icosphere(radius=0.3)
    exported = export_segment_meshes([segment_a, segment_b], tmp_path)

    assert len(exported) == 2
    assert (tmp_path / "segment_001.obj").exists()
    assert (tmp_path / "segment_002.obj").exists()

    scene = build_segmentation_scene(segment_a, [segment_a, segment_b], layout="side-by-side")
    scene_path = tmp_path / "segmentation.obj"
    scene.export(scene_path)
    text = scene_path.read_text(encoding="utf-8")
    assert "o original_mesh" in text
    assert "o segment_001" in text


def test_ransac_detector_can_meet_ten_percent_volume_error_on_box() -> None:
    mesh = trimesh.creation.box(extents=[1.2, 0.7, 0.5])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["box", "sphere", "cylinder", "capsule"],
        max_primitives=2,
        sample_points=4000,
        inside_points=2000,
        cluster_budget=2,
        min_improvement=0.002,
        seed=0,
        padding=0.08,
        voxel_resolution=32,
        detector="ransac",
        surface_samples=3000,
        ransac_local_iterations=20,
        ransac_global_iterations=12,
        ransac_patch_size=32,
    )

    assert result["detector"] == "ransac"
    assert result["primitive_count"] >= 1
    assert result["metrics"]["relative_volume_error"] <= 0.10


def test_detector_scene_can_export_obj() -> None:
    mesh = trimesh.creation.box(extents=[1.0, 0.8, 0.6])
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["box", "sphere", "cylinder", "capsule"],
        max_primitives=1,
        sample_points=2500,
        inside_points=1500,
        cluster_budget=2,
        min_improvement=0.002,
        seed=0,
        padding=0.08,
        voxel_resolution=32,
        detector="ransac",
        surface_samples=2500,
        ransac_local_iterations=12,
        ransac_global_iterations=8,
        ransac_patch_size=24,
    )

    scene = build_detector_scene(mesh, result["detector_specs"], layout="side-by-side")
    tmp_path = Path("/tmp/detector_visualization.obj")
    scene.export(tmp_path)
    text = tmp_path.read_text(encoding="utf-8")

    assert "o original_mesh" in text
    assert "o detector_1_" in text


def test_superquadric_can_fit_sphere_like_shape() -> None:
    mesh = trimesh.creation.icosphere(radius=0.5, subdivisions=2)
    result = approximate_mesh(
        mesh=mesh,
        primitive_kinds=["superquadric"],
        max_primitives=1,
        sample_points=3500,
        inside_points=1800,
        cluster_budget=2,
        min_improvement=0.002,
        seed=4,
        padding=0.08,
        voxel_resolution=32,
        detector="cluster",
        surface_samples=2500,
    )

    assert result["primitive_count"] == 1
    assert result["primitives"][0]["kind"] == "superquadric"
    assert result["metrics"]["relative_volume_error"] < 0.20


def test_resolve_output_paths_creates_output_folder_layout(tmp_path: Path) -> None:
    mesh_path = tmp_path / "demo.obj"
    mesh_path.write_text("# demo\n", encoding="utf-8")
    args = argparse.Namespace(
        mesh=mesh_path,
        output_dir=tmp_path / "output" / "demo",
        export_json=None,
        export_mesh=None,
        export_visualization_obj=None,
        export_detector_visualization_obj=None,
        export_segments_dir=None,
        export_segmentation_obj=None,
        detector="ransac",
        segmenter="coacd",
    )

    paths = resolve_output_paths(args)

    assert paths["output_dir"].exists()
    assert paths["visualization_obj_path"] == args.output_dir / "visualize.obj"
    assert paths["mesh_path"] == args.output_dir / "approx.obj"
    assert paths["detector_visualization_obj_path"] == args.output_dir / "detector.obj"
    assert paths["segments_dir"] == args.output_dir / "segments"
    assert paths["segmentation_obj_path"] == args.output_dir / "segmentation.obj"


def test_validate_args_rejects_too_small_coacd_threshold() -> None:
    args = argparse.Namespace(segmenter="coacd", coacd_threshold=0.008)

    try:
        validate_args(args)
    except SystemExit as exc:
        assert "coacd-threshold" in str(exc)
    else:
        raise AssertionError("validate_args should reject CoACD thresholds below 0.01")
