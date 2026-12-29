import numpy as np
import open3d as o3d
import colorsys
from pathlib import Path

# ---------------------------------------------------------
# Archivos: experimento B (rotación aplicada, sin traslación)
# ---------------------------------------------------------
DATA_DIR = Path.home() / "research/VoxelKP" / "data"

CLOUD_FILE = DATA_DIR / "hesai_rotated.npz"
PRED_FILE = DATA_DIR / "hesai_rotated_predictions.npz"

TOP_K = 10
POINT_SIZE = 2.0
KEYPOINT_SIZE = 9.0

# ---------------------------------------------------------
# Orden de los 14 keypoints de Waymo / VoxelKP
# ---------------------------------------------------------
KEYPOINT_NAMES = [
    "Nose",
    "Left shoulder",
    "Right shoulder",
    "Left elbow",
    "Right elbow",
    "Left wrist",
    "Right wrist",
    "Left hip",
    "Right hip",
    "Left knee",
    "Right knee",
    "Left ankle",
    "Right ankle",
    "Head center",
]

# Conexiones anatómicas del esqueleto VoxelKP
JOINTS_A = [0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 13, 1, 2, 1, 7]
JOINTS_B = [13, 3, 4, 5, 6, 9, 10, 11, 12, 1, 2, 7, 8, 2, 8]

# ---------------------------------------------------------
# Colores para distinguir los keypoints
# ---------------------------------------------------------
def joint_color(index):
    hue = index / len(KEYPOINT_NAMES)
    return colorsys.hsv_to_rgb(hue, 0.9, 1.0)


# ---------------------------------------------------------
# Construir esquinas de una caja 3D
# Box: [x, y, z, dx, dy, dz, yaw]
# ---------------------------------------------------------
def box_corners(box):
    x, y, z, dx, dy, dz, yaw = box

    corners = np.array([
        [-dx/2, -dy/2, -dz/2],
        [ dx/2, -dy/2, -dz/2],
        [ dx/2,  dy/2, -dz/2],
        [-dx/2,  dy/2, -dz/2],
        [-dx/2, -dy/2,  dz/2],
        [ dx/2, -dy/2,  dz/2],
        [ dx/2,  dy/2,  dz/2],
        [-dx/2,  dy/2,  dz/2],
    ])

    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])

    return corners @ R.T + np.array([x, y, z])


BOX_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
]


# ---------------------------------------------------------
# Cargar nube rotada (sin traslación)
# ---------------------------------------------------------
cloud_data = np.load(CLOUD_FILE)

xyz = np.column_stack([
    cloud_data["x"],
    cloud_data["y"],
    cloud_data["z"],
]).astype(np.float64)

intensity = cloud_data["intensity"].astype(np.float64)

valid = np.isfinite(xyz).all(axis=1)
valid &= np.isfinite(intensity)
valid &= np.any(xyz != 0, axis=1)

xyz = xyz[valid]
intensity = intensity[valid]

print("\n========== NUBE HESAI ROTADA ==========")
print("Frame:", cloud_data["frame_id"])
print("Puntos válidos:", len(xyz))
print("XYZ min:", xyz.min(axis=0))
print("XYZ max:", xyz.max(axis=0))


# ---------------------------------------------------------
# Cargar predicciones del experimento B
# ---------------------------------------------------------
pred = np.load(PRED_FILE)

boxes = pred["pred_boxes"]
keypoints = pred["pred_kps"]
scores = pred["pred_scores"]
visibility = pred["pred_kps_vis"]

print("\n========== PREDICCIONES EXPERIMENTO B ==========")
print("Experimento:", pred["experiment"])
print("Detecciones:", len(scores))
print("Shape boxes:", boxes.shape)
print("Shape keypoints:", keypoints.shape)
print("Shape visibility:", visibility.shape)

order = np.argsort(scores)[::-1][:TOP_K]


# ---------------------------------------------------------
# Nube de puntos coloreada según intensidad
# ---------------------------------------------------------
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(xyz)

i_min = intensity.min()
i_max = intensity.max()

if i_max > i_min:
    gray = (intensity - i_min) / (i_max - i_min)
else:
    gray = np.zeros_like(intensity)

gray = 0.15 + 0.75 * gray
colors = np.column_stack([gray, gray, gray])
pcd.colors = o3d.utility.Vector3dVector(colors)


# ---------------------------------------------------------
# Inicializar visualizador
# ---------------------------------------------------------
app = o3d.visualization.gui.Application.instance
app.initialize()

vis = o3d.visualization.O3DVisualizer(
    "VoxelKP - Hesai rotated point cloud - Experiment B",
    1400,
    900
)
vis.show_settings = True


# ---------------------------------------------------------
# Geometrías de detecciones
# ---------------------------------------------------------
for rank, det_idx in enumerate(order):

    box = boxes[det_idx]
    kps = keypoints[det_idx]
    score = float(scores[det_idx])

    print(f"\nRank {rank} | Detección {det_idx} | Score: {score:.4f}")
    print("Box:", box)

    # Caja 3D
    corners = box_corners(box)

    box_lines = o3d.geometry.LineSet()
    box_lines.points = o3d.utility.Vector3dVector(corners)
    box_lines.lines = o3d.utility.Vector2iVector(BOX_EDGES)
    box_lines.paint_uniform_color([1.0, 0.65, 0.0])

    vis.add_geometry(f"Detection_{det_idx}_box", box_lines)

    # Esqueleto
    skeleton_lines = list(zip(JOINTS_A, JOINTS_B))
    skeleton_colors = [[0.0, 1.0, 0.2] for _ in skeleton_lines]

    skeleton = o3d.geometry.LineSet()
    skeleton.points = o3d.utility.Vector3dVector(kps)
    skeleton.lines = o3d.utility.Vector2iVector(skeleton_lines)
    skeleton.colors = o3d.utility.Vector3dVector(skeleton_colors)

    vis.add_geometry(f"Detection_{det_idx}_skeleton", skeleton)

    # Keypoints: esfera y etiqueta
    for j, name in enumerate(KEYPOINT_NAMES):
        point = kps[j]
        color = joint_color(j)

        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.07)
        sphere.translate(point)
        sphere.paint_uniform_color(color)
        vis.add_geometry(f"Detection_{det_idx}_keypoint_{j}", sphere)

        label = f"D{det_idx} - {j}: {name}"
        vis.add_3d_label(point, label)

    # Centro de la caja
    center = o3d.geometry.TriangleMesh.create_sphere(radius=0.08)
    center.translate(box[:3])
    center.paint_uniform_color([1.0, 0.0, 0.0])
    vis.add_geometry(f"Detection_{det_idx}_center", center)

    print("Keypoints:")
    for j, name in enumerate(KEYPOINT_NAMES):
        print(
            f"  {j:2d} {name:16s} "
            f"XYZ={kps[j]} "
            f"vis={float(visibility[det_idx][j]):.3f}"
        )


# ---------------------------------------------------------
# Ejes del sistema de coordenadas
# ---------------------------------------------------------
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=1.0,
    origin=[0, 0, 0]
)
vis.add_geometry("LiDAR_rotated_axes", axes)

# Agregar nube al visualizador
vis.add_geometry("Hesai_rotated_point_cloud", pcd)

vis.reset_camera_to_default()

print("\nVisualizando las", len(order), "detecciones del experimento B.")
print("Sistema: nube rotada, sin traslación.")
print("Cierra la ventana para terminar.")

app.add_window(vis)
app.run()
