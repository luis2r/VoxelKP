
import numpy as np
import open3d as o3d
from pathlib import Path

DATA = Path.home() / "research/VoxelKP/data"

cloud = np.load(DATA / "hesai_rotated.npz")
pred = np.load(DATA / "hesai_rotated_predictions.npz")

# Nube LiDAR
xyz = np.column_stack([
    cloud["x"], cloud["y"], cloud["z"]
]).astype(np.float64)

valid = np.isfinite(xyz).all(axis=1)
valid &= np.any(xyz != 0, axis=1)
xyz = xyz[valid]

# Filtrar puntos dentro del rango del modelo
lo = np.array([-75.2, -75.2, -2.0])
hi = np.array([75.2, 75.2, 4.0])
inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
xyz = xyz[inside]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(xyz)
pcd.paint_uniform_color([0.65, 0.65, 0.65])

# Predicciones
boxes = pred["pred_boxes"]
keypoints = pred["pred_kps"]
scores = pred["pred_scores"]

order = np.argsort(scores)[::-1][:10]

# Conexiones del esqueleto VoxelKP
edges = [
    (0, 13), (1, 3), (2, 4),
    (3, 5), (4, 6),
    (7, 9), (8, 10),
    (9, 11), (10, 12),
    (13, 1), (13, 2),
    (1, 7), (2, 8),
    (1, 2), (7, 8)
]

geometries = [pcd]

for rank, idx in enumerate(order):
    box = boxes[idx]
    kp = keypoints[idx]

    cx, cy, cz, dx, dy, dz, yaw = box

    # Caja 3D
    obb = o3d.geometry.OrientedBoundingBox(
        center=np.array([cx, cy, cz]),
        R=o3d.geometry.get_rotation_matrix_from_xyz(
            [0, 0, yaw]
        ),
        extent=np.array([dx, dy, dz])
    )
    obb.color = [1.0, 0.45, 0.0]
    geometries.append(obb)

    # Keypoints
    kp_pcd = o3d.geometry.PointCloud()
    kp_pcd.points = o3d.utility.Vector3dVector(kp)
    kp_pcd.paint_uniform_color([1.0, 0.0, 0.0])
    geometries.append(kp_pcd)

    # Esqueleto
    lines = [
        [a, b] for a, b in edges
        if np.isfinite(kp[[a, b]]).all()
    ]

    skeleton = o3d.geometry.LineSet()
    skeleton.points = o3d.utility.Vector3dVector(kp)
    skeleton.lines = o3d.utility.Vector2iVector(lines)
    skeleton.colors = o3d.utility.Vector3dVector(
        [[0.0, 1.0, 0.0] for _ in lines]
    )
    geometries.append(skeleton)

    print(
        f"Rank {rank} | índice {idx} | "
        f"score {scores[idx]:.4f} | "
        f"centro {box[:3]}"
    )

# Ejes del sistema de coordenadas
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=2.0
)
geometries.append(axes)

print("\nAbriendo visualización...")
o3d.visualization.draw_geometries(
    geometries,
    window_name="VoxelKP - Hesai - Experimento B",
    width=1400,
    height=900,
    point_show_normal=False
)

