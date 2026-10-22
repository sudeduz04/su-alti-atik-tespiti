import json
from pathlib import Path

proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "dataset" / "material_version"


def video_adlarini_oku(bolum):
    etiket_yolu = veri_klasoru / f"instances_{bolum}_trashcan.json"

    with etiket_yolu.open("r", encoding="utf-8") as dosya:
        veri = json.load(dosya)

    videolar = set()

    for goruntu in veri["images"]:
        dosya_adi = Path(goruntu["file_name"]).name

        if "_frame" not in dosya_adi:
            raise ValueError(f"Beklenmeyen dosya adı: {dosya_adi}")

        video_adi = dosya_adi.split("_frame")[0]
        videolar.add(video_adi)

    return videolar


train_videolari = video_adlarini_oku("train")
val_videolari = video_adlarini_oku("val")

# & işareti iki kümenin ortak elemanlarını bulur.
ortak_videolar = train_videolari & val_videolari

print("Eğitim grubundaki video sayısı:", len(train_videolari))
print("Doğrulama grubundaki video sayısı:", len(val_videolari))
print("İki grupta ortak video sayısı:", len(ortak_videolar))

if ortak_videolar:
    print("\nOrtak videolardan ilk 10 örnek:")
    for video in sorted(ortak_videolar)[:10]:
        print("-", video)

    print("\nEğitimden önce video bazında yeniden bölme gerekiyor.")
else:
    print("\nDosya adlarına göre ortak video bulunmadı.")