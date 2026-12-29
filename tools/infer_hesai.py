import sys
import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pcdet" / "ops" / "sptr"))

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.dataset import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "hesai_raw_frame.npz")
    )
    parser.add_argument(
        "--config",
        default=str(
            ROOT / "tools/cfgs/waymo_models/"
            "kp_effv2next4_voxelnext_iou_aug_bev_channel.yaml"
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints/voxelkp_checkpoint.pth")
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "data/hesai_raw_predictions.npz")
    )
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")

    print("\n========== VoxelKP - HESAI INFERENCE A ==========")
    print("GPU:", torch.cuda.get_device_name(0))

    # ------------------------------------------------
    # 1. Cargar nube Hesai
    # ------------------------------------------------
    data = np.load(args.input)

    xyz = np.column_stack([
        data["x"], data["y"], data["z"]
    ]).astype(np.float32)

    intensity = np.asarray(
        data["intensity"], dtype=np.float32
    )

    finite = np.isfinite(xyz).all(axis=1)
    nonzero = np.any(xyz != 0, axis=1)
    valid = finite & nonzero

    xyz = xyz[valid]
    intensity = intensity[valid]

    # No usamos ring como elongation.
    # Hesai no proporciona elongation en este PointCloud2.
    elongation = np.zeros(
        (len(xyz), 1), dtype=np.float32
    )

    # Formato esperado: x, y, z, intensity, elongation
    points = np.column_stack([
        xyz, intensity, elongation[:, 0]
    ]).astype(np.float32)

    print("\n[1] Nube de entrada")
    print("Frame:", str(data["frame_id"]))
    print("Puntos originales:", len(valid))
    print("Puntos válidos:", len(points))
    print("Características:", points.shape[1])
    print("XYZ mínimo:", xyz.min(axis=0))
    print("XYZ máximo:", xyz.max(axis=0))
    print("Rotación aplicada: NO")

    # ------------------------------------------------
    # 2. Cargar configuración
    # ------------------------------------------------
    cfg_from_yaml_file(args.config, cfg)

    logger = common_utils.create_logger()

    print("\n[2] Configuración")
    print("Clases:", cfg.CLASS_NAMES)
    print("Point cloud range:", cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
    print("Voxel size:", cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE
          if hasattr(cfg.DATA_CONFIG.DATA_PROCESSOR[-1], "VOXEL_SIZE")
          else "Consultar configuración")

    # ------------------------------------------------
    # 3. Construir DatasetTemplate
    # ------------------------------------------------
    dataset = DatasetTemplate(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=ROOT,
        logger=logger
    )

    # Misma semilla para reproducir el shuffle de test.
    np.random.seed(42)

    sample = {
        "points": points,
        "frame_id": "hesai_raw"
    }

    sample = dataset.prepare_data(sample)

    print("\n[3] Procesamiento")
    print("Puntos después de prepare_data:",
          sample["points"].shape[0])
    print("Voxels:", sample["voxels"].shape[0])
    print("Coordenadas voxel:", sample["voxel_coords"].shape)

    batch_dict = dataset.collate_batch([sample])

    # ------------------------------------------------
    # 4. Construir modelo
    # ------------------------------------------------
    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset
    )

    # Compatibilidad con torch.load en PyTorch reciente.
    original_load = torch.load

    def compatible_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = compatible_load

    try:
        model.load_params_from_file(
            filename=args.checkpoint,
            logger=logger,
            to_cpu=True
        )
    finally:
        torch.load = original_load

    model.cuda()
    model.eval()

    print("\n[4] Modelo cargado correctamente")

    # ------------------------------------------------
    # 5. Inferencia
    # ------------------------------------------------
    load_data_to_gpu(batch_dict)

    with torch.no_grad():
        predictions, _ = model(batch_dict)

    pred = predictions[0]

    pred_boxes = to_numpy(pred["pred_boxes"])
    pred_kps = to_numpy(pred["pred_kps"])
    pred_kps_vis = to_numpy(pred["pred_kps_vis"])
    pred_scores = to_numpy(pred["pred_scores"])
    pred_labels = to_numpy(pred["pred_labels"])

    # ------------------------------------------------
    # 6. Resultados
    # ------------------------------------------------
    print("\n========== RESULTADOS ==========")
    print("Boxes:", pred_boxes.shape)
    print("Keypoints:", pred_kps.shape)
    print("Keypoints visibility:", pred_kps_vis.shape)
    print("Scores:", pred_scores.shape)
    print("Labels:", pred_labels.shape)

    print("Número de detecciones:", len(pred_scores))

    if len(pred_scores) > 0:
        print("Score mínimo:", float(pred_scores.min()))
        print("Score máximo:", float(pred_scores.max()))
        print("Score promedio:", float(pred_scores.mean()))

        for i, score in enumerate(pred_scores):
            print(
                f"Detección {i}: "
                f"score={float(score):.4f}, "
                f"label={int(pred_labels[i])}"
            )
    else:
        print("No se detectaron personas con el umbral configurado.")

    # ------------------------------------------------
    # 7. Guardar resultados
    # ------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        pred_boxes=pred_boxes,
        pred_kps=pred_kps,
        pred_kps_vis=pred_kps_vis,
        pred_scores=pred_scores,
        pred_labels=pred_labels,
        input_xyz=xyz,
        input_intensity=intensity,
        frame_id="hesai_lidar",
        experiment="A_raw_no_rotation",
        elongation_assumed_zero=True,
        random_seed=42
    )

    print("\nResultados guardados en:")
    print(output_path)
    print("\n========== FIN DE INFERENCIA ==========")


if __name__ == "__main__":
    main()
