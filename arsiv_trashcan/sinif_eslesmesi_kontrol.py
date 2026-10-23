from pathlib import Path

import yaml
from ultralytics import YOLO

proje = Path(__file__).resolve().parent

model = YOLO(
    str(proje / "runs" / "ham_baslangic-2" / "weights" / "best.pt")
)

with (proje / "data" / "yolo_ham" / "data.yaml").open(
    "r", encoding="utf-8"
) as dosya:
    ayarlar = yaml.safe_load(dosya)

veri_isimleri = ayarlar["names"]

if isinstance(veri_isimleri, list):
    veri_isimleri = dict(enumerate(veri_isimleri))
else:
    veri_isimleri = {
        int(numara): ad for numara, ad in veri_isimleri.items()
    }

print("MODELDEKİ SINIFLAR")
for numara, ad in model.names.items():
    print(numara, ad)

print("\nVERİ SETİNDEKİ SINIFLAR")
for numara, ad in veri_isimleri.items():
    print(numara, ad)

print("\nEşleştirmeler aynı mı?", model.names == veri_isimleri)