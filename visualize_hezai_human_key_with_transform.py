
import numpy as np
from pathlib import Path

data_dir = Path.home() / "research/VoxelKP" / "data"

input_file = data_dir / "hesai_raw_frame.npz"
output_file = data_dir / "hesai_rotated.npz"

data = np.load(input_file)

xyz = np.column_stack([
    data["x"],
    data["y"],
    data["z"]
]).astype(np.float32)

# Solo rotación: sin traslación
R = np.array([
    [0.0,  0.0, -1.0],
    [1.0,  0.0,  0.0],
    [0.0, -1.0,  0.0]
], dtype=np.float32)

# Transformar puntos
xyz_rotated = (R @ xyz.T).T

# Guardar conservando los datos originales
np.savez_compressed(
    output_file,
    x=xyz_rotated[:, 0],
    y=xyz_rotated[:, 1],
    z=xyz_rotated[:, 2],
    intensity=data["intensity"],
    ring=data["ring"],
    timestamp=data["timestamp"],
    frame_id=np.array("hesai_rotated"),
    stamp_sec=data["stamp_sec"],
    stamp_nanosec=data["stamp_nanosec"]
)

valid = np.isfinite(xyz_rotated).all(axis=1)
valid &= np.any(xyz_rotated != 0, axis=1)

print("Archivo:", output_file)
print("Transformación: solo rotación")
print("Traslación aplicada: ninguna")
print("Puntos:", len(xyz_rotated))
print("XYZ min:", xyz_rotated[valid].min(axis=0))
print("XYZ max:", xyz_rotated[valid].max(axis=0))
print("Matriz R:")
print(R)

