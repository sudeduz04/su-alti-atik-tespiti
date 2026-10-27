from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    proje = Path(__file__).resolve().parent
    veri_ayari = proje / "data" / "seaclear_yolo_clahe" / "data.yaml"
    agirlik = proje / "yolo11n.pt"

    if not veri_ayari.is_file():
        raise FileNotFoundError(veri_ayari)

    if not agirlik.is_file():
        raise FileNotFoundError(agirlik)

    cihaz = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Kullanılan cihaz:", cihaz)

    # Eski veri setinde eğitilmiş modelden değil,
    # önceden eğitilmiş başlangıç ağırlığından başlıyoruz.
    model = YOLO(str(agirlik))

    model.train(
        data=str(veri_ayari),
        epochs=5,
        imgsz=640,
        batch=4,
        device=cihaz,
        workers=0,
        cache=False,
        fraction=1.0,

        optimizer="AdamW",
        lr0=0.001,
        momentum=0.9,
        weight_decay=0.0005,
        lrf=0.01,

        patience=5,
        close_mosaic=0,
        seed=42,

        project=str(proje / "runs"),
        name="seaclear_clahe_hafif_renk",
        plots=True,
        save=True,

        hsv_h=0.005,
        hsv_s=0.3,
        hsv_v=0.2,
    )


if __name__ == "__main__":
    main()