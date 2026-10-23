from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    proje = Path(__file__).resolve().parent
    veri_ayari = proje / "data" / "yolo_ham" / "data.yaml"

    if not veri_ayari.is_file():
        raise FileNotFoundError(
            f"Veri ayarı bulunamadı: {veri_ayari}"
        )

    # Mac grafik işlemcisi kullanılabiliyorsa onu seç.
    cihaz = "mps" if torch.backends.mps.is_available() else "cpu"

    print("Kullanılacak cihaz:", cihaz)
    print("Tam eğitim verisiyle eğitim başlıyor.")

    # Önceden eğitilmiş başlangıç modelini yükle.
    model = YOLO(str(proje / "yolo11n.pt"))

    model.train(
        data=str(veri_ayari),
        epochs=15,
        imgsz=640,
        batch=4,
        device=cihaz,
        workers=0,
        cache=False,
        fraction=1.0,

        optimizer="AdamW",
        lr0=0.0001,
        lrf=0.01,

        patience=5,
        close_mosaic=5,
        project=str(proje / "runs"),
        name="ham_dusuk_ogrenme_hizi",
        seed=42
    )


if __name__ == "__main__":
    main()