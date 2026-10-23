import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def renk_dengele(resim):
    resim = resim.astype(np.float32)
    ortalamalar = resim.mean(axis=(0, 1))
    hedef = ortalamalar.mean()

    katsayilar = np.clip(
        hedef / np.maximum(ortalamalar, 1.0),
        0.5,
        2.0
    )

    return np.clip(resim * katsayilar, 0, 255).astype(np.uint8)


def clahe_uygula(resim):
    lab = cv2.cvtColor(resim, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.2,
        tileGridSize=(8, 8)
    )

    sonuc = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(sonuc, cv2.COLOR_LAB2BGR)


def bilateral_clahe(resim):
    filtrelenmis = cv2.bilateralFilter(
        resim, d=5, sigmaColor=25, sigmaSpace=25
    )
    return clahe_uygula(filtrelenmis)


def main():
    proje = Path(__file__).resolve().parent
    kaynak = proje / "data" / "yolo_ham"
    deney = proje / "data" / "on_isleme_deneyi"
    sonuc_klasoru = proje / "outputs" / "on_isleme_deneyi"
    sonuc_klasoru.mkdir(parents=True, exist_ok=True)

    model_yolu = (
        proje / "runs" / "ham_baslangic-2" / "weights" / "best.pt"
    )

    with (kaynak / "data.yaml").open(
        "r", encoding="utf-8"
    ) as dosya:
        siniflar = yaml.safe_load(dosya)["names"]

    goruntuler = sorted(
        yol for yol in (kaynak / "images" / "val").iterdir()
        if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not goruntuler:
        raise FileNotFoundError("Doğrulama görüntüleri bulunamadı.")

    if not model_yolu.is_file():
        raise FileNotFoundError(f"Model bulunamadı: {model_yolu}")

    # Her sürümü PNG kaydederek ek JPEG sıkıştırmasını önlüyoruz.
    yontemler = {
        "ham": lambda resim: resim,
        "renk_dengeleme": renk_dengele,
        "clahe": clahe_uygula,
        "bilateral_clahe": bilateral_clahe
    }

    if deney.exists():
        raise FileExistsError(
            f"Deney klasörü zaten var: {deney}\n"
            "Yeni deney için koddaki klasör adını değiştir."
        )

    # Önce bütün etiketlerin bulunduğunu kontrol et.
    for yol in goruntuler:
        etiket = kaynak / "labels" / "val" / f"{yol.stem}.txt"
        if not etiket.is_file():
            raise FileNotFoundError(f"Etiket bulunamadı: {etiket}")

    sonuclar = []

    for ad, islem in yontemler.items():
        print(f"\n--- {ad.upper()} HAZIRLANIYOR ---")

        kok = deney / ad
        resim_klasoru = kok / "images" / "val"
        etiket_klasoru = kok / "labels" / "val"

        resim_klasoru.mkdir(parents=True)
        etiket_klasoru.mkdir(parents=True)

        for sira, yol in enumerate(goruntuler, start=1):
            resim = cv2.imread(str(yol))

            if resim is None:
                raise ValueError(f"Görüntü okunamadı: {yol}")

            islenmis = islem(resim)
            hedef_yolu = resim_klasoru / f"{yol.stem}.png"

            if not cv2.imwrite(str(hedef_yolu), islenmis):
                raise OSError(f"Kaydedilemedi: {hedef_yolu}")

            shutil.copy2(
                kaynak / "labels" / "val" / f"{yol.stem}.txt",
                etiket_klasoru / f"{yol.stem}.txt"
            )

            if sira % 200 == 0:
                print(f"{sira}/{len(goruntuler)} görüntü hazır.")

        ayar_yolu = kok / "data.yaml"

        # Eğitim yapılmıyor; train yolu sadece veri ayarının
        # eksiksiz olması için mevcut eğitim klasörünü gösteriyor.
        ayarlar = {
            "path": str(kok),
            "train": str(kaynak / "images" / "train"),
            "val": "images/val",
            "names": siniflar
        }

        with ayar_yolu.open("w", encoding="utf-8") as dosya:
            yaml.safe_dump(
                ayarlar, dosya,
                allow_unicode=True,
                sort_keys=False
            )

        # Her değerlendirmede aynı ağırlıkları yeniden yükle.
        model = YOLO(str(model_yolu))

        metrikler = model.val(
            data=str(ayar_yolu),
            split="val",
            imgsz=640,
            batch=4,
            device="cpu",
            workers=0,
            conf=0.001,
            iou=0.7,
            max_det=300,
            augment=False,
            half=False,
            plots=False,
            project=str(proje / "runs"),
            name=f"on_isleme_{ad}"
        )

        sonuclar.append({
            "yontem": ad,
            "precision": float(metrikler.box.mp),
            "recall": float(metrikler.box.mr),
            "mAP50": float(metrikler.box.map50),
            "mAP50_95": float(metrikler.box.map)
        })

        # Her yöntemden sonra sonuçları kaydet.
        with (sonuc_klasoru / "sonuclar.csv").open(
            "w", newline="", encoding="utf-8"
        ) as dosya:
            yazici = csv.DictWriter(
                dosya,
                fieldnames=list(sonuclar[0])
            )
            yazici.writeheader()
            yazici.writerows(sonuclar)

    print("\n--- KARŞILAŞTIRMA ---")
    print(f"{'Yöntem':<20} {'mAP50':>10} {'mAP50-95':>12}")

    for sonuc in sonuclar:
        print(
            f"{sonuc['yontem']:<20} "
            f"{sonuc['mAP50'] * 100:>9.2f}% "
            f"{sonuc['mAP50_95'] * 100:>11.2f}%"
        )

    print("\nSonuç dosyası:", sonuc_klasoru / "sonuclar.csv")


if __name__ == "__main__":
    main()