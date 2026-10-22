import json
from pathlib import Path
from collections import Counter

# Proje ve veri seti yolları
proje_klasoru = Path(__file__).resolve().parent
veri_klasoru = (
    proje_klasoru / "data" / "dataset" / "material_version"
)

# Eğitim ve doğrulama verilerini ayrı ayrı incele.
for bolum in ["train", "val"]:
    etiket_yolu = veri_klasoru / f"instances_{bolum}_trashcan.json"

    with etiket_yolu.open("r", encoding="utf-8") as dosya:
        veri = json.load(dosya)

    # Sınıf numaralarını sınıf adlarıyla eşleştir.
    siniflar = {
        sinif["id"]: sinif["name"]
        for sinif in veri["categories"]
    }

    # Her sınıftan kaç nesne etiketlendiğini say.
    sayilar = Counter(
        etiket["category_id"]
        for etiket in veri["annotations"]
    )

    print(f"\n--- {bolum.upper()} ---")
    print("Görüntü sayısı:", len(veri["images"]))
    print("Etiketlenmiş nesne sayısı:", len(veri["annotations"]))

    print("\nSınıf ve nesne sayısı:")
    for sinif_id, sinif_adi in siniflar.items():
        print(f"{sinif_adi}: {sayilar[sinif_id]}")