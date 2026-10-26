import json
import shutil
from pathlib import Path

import cv2

proje = Path(__file__).resolve().parent
kaynak = proje / "data" / "seaclear_yolo"
hedef = proje / "data" / "seaclear_yolo_clahe"

if hedef.exists():
    raise FileExistsError(
        f"Bu klasör zaten var: {hedef}\n"
        "Mevcut dosyalara dokunulmadı."
    )

# Yazmaya başlamadan önce kaynak dosyaları kontrol et.
listeler = {}

for grup in ["train", "val"]:
    resimler = sorted(
        yol
        for yol in (kaynak / "images" / grup).iterdir()
        if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not resimler:
        raise ValueError(f"Görüntü bulunamadı: {grup}")

    for yol in resimler:
        etiket = kaynak / "labels" / grup / f"{yol.stem}.txt"
        if not etiket.is_file():
            raise FileNotFoundError(etiket)

    listeler[grup] = resimler

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for grup, resimler in listeler.items():
    resim_hedefi = hedef / "images" / grup
    etiket_hedefi = hedef / "labels" / grup

    resim_hedefi.mkdir(parents=True)
    etiket_hedefi.mkdir(parents=True)

    for sira, yol in enumerate(resimler, start=1):
        ham = cv2.imread(str(yol))

        if ham is None:
            raise ValueError(f"Görüntü okunamadı: {yol}")

        lab = cv2.cvtColor(ham, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        sonuc = cv2.cvtColor(
            cv2.merge((clahe.apply(l), a, b)),
            cv2.COLOR_LAB2BGR
        )

        # PNG kullanarak ilave kayıplı sıkıştırmadan kaçın.
        sonuc_yolu = resim_hedefi / f"{yol.stem}.png"

        if not cv2.imwrite(str(sonuc_yolu), sonuc):
            raise IOError(f"Görüntü kaydedilemedi: {sonuc_yolu}")

        # Boyut ve nesne konumları değişmediği için
        # aynı etiketleri kullanıyoruz.
        shutil.copyfile(
            kaynak / "labels" / grup / f"{yol.stem}.txt",
            etiket_hedefi / f"{yol.stem}.txt"
        )

        if sira % 250 == 0 or sira == len(resimler):
            print(f"{grup}: {sira}/{len(resimler)}", flush=True)

ayar = (
    f"path: {json.dumps(str(hedef.resolve()), ensure_ascii=False)}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: can_metal\n"
    "  1: bottle_plastic\n"
    "  2: bottle_glass\n"
    "  3: tire_rubber\n"
)

(hedef / "data.yaml").write_text(ayar, encoding="utf-8")

print("\nHazırlık tamamlandı.")
print("Eğitim görüntüsü:", len(listeler["train"]))
print("Doğrulama görüntüsü:", len(listeler["val"]))
print("Veri ayarı:", hedef / "data.yaml")