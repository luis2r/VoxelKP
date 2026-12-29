
import numpy as np
from pathlib import Path

D = Path.home() / "research/VoxelKP/data"

cloud = np.load(D / "hesai_rotated.npz")
pred = np.load(D / "hesai_rotated_predictions.npz")

xyz = np.column_stack([
    cloud["x"], cloud["y"], cloud["z"]
])

valid = np.isfinite(xyz).all(axis=1)
valid &= np.any(xyz != 0, axis=1)
xyz = xyz[valid]

# Rango configurado en VoxelKP
lo = np.array([-75.2, -75.2, -2.0])
hi = np.array([75.2, 75.2, 4.0])

inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)

print("\n===== RANGO DE PUNTOS =====")
print("Total válidos:", len(xyz))
print("Dentro del rango:", inside.sum())
print("Fuera del rango:", (~inside).sum())
print("Porcentaje dentro:", 100 * inside.mean())

# Comprobar puntos dentro de las 10 cajas principales
boxes = pred["pred_boxes"]
scores = pred["pred_scores"]

order = np.argsort(scores)[::-1]

print("\n===== SOPORTE DE LAS CAJAS =====")

for rank, idx in enumerate(order[:10]):
    cx, cy, cz, dx, dy, dz, yaw = boxes[idx]

    q = xyz - np.array([cx, cy, cz])

    c, s = np.cos(yaw), np.sin(yaw)

    lx = c*q[:, 0] + s*q[:, 1]
    ly = -s*q[:, 0] + c*q[:, 1]
    lz = q[:, 2]

    mask = (
        (np.abs(lx) <= dx/2) &
        (np.abs(ly) <= dy/2) &
        (np.abs(lz) <= dz/2)
    )

    print(
        f"Rank {rank} | idx {idx} | "
        f"score {scores[idx]:.4f} | "
        f"puntos {mask.sum()} | "
        f"centro {boxes[idx][:3]}"
    )

