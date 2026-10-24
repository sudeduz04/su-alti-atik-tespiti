import json
from pathlib import Path
from collections import Counter

# Veri setinin bulunduğu yolu oluştur.
proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "seaclear"
etiket_yolu = veri_klasoru / "dataset.json"

if not etiket_yolu.is_file():
    raise FileNotFoundError(
        f"Etiket dosyası bulunamadı:\n{etiket_yolu}"
    )

# JSON etiket dosyasını oku.
with etiket_yolu.open("r", encoding="utf-8") as dosya:
    veri = json.load(dosya)

# Her sınıfa ait etiketlenmiş nesneleri say.
sayilar = Counter(
    etiket["category_id"]
    for etiket in veri["annotations"]
)

print("Görüntü sayısı:", len(veri["images"]))
print("Etiketli nesne sayısı:", len(veri["annotations"]))
print("Sınıf sayısı:", len(veri["categories"]))

print("\nSINIFLAR VE NESNE SAYILARI")

for sinif in veri["categories"]:
    print(f"{sinif['id']} | {sinif['name']}: {sayilar[sinif['id']]}")

# Görüntü yollarının nasıl yazıldığını incele.
print("\nİLK 3 GÖRÜNTÜ KAYDI")

for goruntu in veri["images"][:3]:
    print(goruntu)