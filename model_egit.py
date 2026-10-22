from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    proje = Path(__file__).resolve().parent
    veri_ayari = proje / "data" / "yolo_ham" / "data.yaml"

    if not veri_ayari.is_file():
        raise FileNotFoundError(f"Veri ayarı bulunamadı: {veri_ayari}")

    # Mac grafik işlemcisi kullanılabiliyorsa MPS'yi seç.
    cihaz = "mps" if torch.backends.mps.is_available() else "cpu"

    print("PyTorch sürümü:", torch.__version__)
    print("Kullanılacak cihaz:", cihaz)

    # Küçük, önceden eğitilmiş bir model yükle.
    # İlk çalıştırmada model dosyası internetten indirilir.
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(veri_ayari),
        epochs=3,
        imgsz=416,
        batch=4,
        device=cihaz,
        workers=0,
        cache=False,
        fraction=0.1,
        close_mosaic=0,
        project=str(proje / "runs"),
        name="ham_deneme",
        seed=42
    )


if __name__ == "__main__":
    main()