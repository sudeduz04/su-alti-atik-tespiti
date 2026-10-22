import json
import random
from pathlib import Path
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 1. Dosya yollarını belirle.
proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "dataset" / "material_version"
etiket_yolu = veri_klasoru / "instances_train_trashcan.json"
goruntu_klasoru = veri_klasoru / "train"

# 2. Etiket dosyasını oku.
with etiket_yolu.open("r", encoding="utf-8") as dosya:
    veri = json.load(dosya)

siniflar = {
    sinif["id"]: sinif["name"]
    for sinif in veri["categories"]
}

# Atık sınıflarını adlarında geçen "trash" kelimesiyle seç.
atik_siniflari = {
    sinif_id
    for sinif_id, ad in siniflar.items()
    if "trash" in ad.lower()
}

if not atik_siniflari:
    raise ValueError(
        "Adında 'trash' geçen sınıf bulunamadı. "
        f"Sınıf adları: {list(siniflar.values())}"
    )

print("Gösterilecek atık sınıfları:")
for sinif_id in sorted(atik_siniflari):
    print("-", siniflar[sinif_id])

# 3. Atık etiketlerini ait oldukları görüntüye göre grupla.
etiketler = defaultdict(list)

for etiket in veri["annotations"]:
    if etiket["category_id"] in atik_siniflari:
        etiketler[etiket["image_id"]].append(etiket)

# Yalnızca atık etiketi bulunan görüntüleri al.
adaylar = [
    bilgi for bilgi in veri["images"]
    if bilgi["id"] in etiketler
]

# JSON'daki dosya yollarının farklı yazılmasına karşı dosyaları indeksle.
dosyalar = {
    yol.name: yol
    for yol in goruntu_klasoru.rglob("*")
    if yol.is_file() and yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

# 4. Rastgele en fazla 6 görüntü seç.
random.seed(15)
secilenler = random.sample(adaylar, min(6, len(adaylar)))

fig, eksenler = plt.subplots(2, 3, figsize=(16, 9))

for eksen in eksenler.flat:
    eksen.axis("off")

for eksen, bilgi in zip(eksenler.flat, secilenler):
    dosya_adi = Path(bilgi["file_name"]).name
    goruntu_yolu = dosyalar.get(dosya_adi)

    if goruntu_yolu is None:
        eksen.set_title(f"Dosya bulunamadı:\n{dosya_adi}")
        continue

    goruntu = cv2.imread(str(goruntu_yolu))

    if goruntu is None:
        eksen.set_title(f"Okunamadı:\n{dosya_adi}")
        continue

    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    eksen.imshow(rgb)

    # 5. Hazır etiket kutularını ve sınıf adlarını çiz.
    for etiket in etiketler[bilgi["id"]]:
        x, y, genislik, yukseklik = etiket["bbox"]
        sinif_adi = siniflar[etiket["category_id"]]

        kutu = Rectangle(
            (x, y),
            genislik,
            yukseklik,
            linewidth=2,
            edgecolor="yellow",
            facecolor="none"
        )
        eksen.add_patch(kutu)

        eksen.text(
            x, max(0, y - 4),
            sinif_adi,
            fontsize=8,
            color="black",
            backgroundcolor="yellow"
        )

    eksen.set_title(dosya_adi, fontsize=9)

plt.tight_layout()

# 6. Sonucu kaydet ve ekranda göster.
cikti_klasoru = proje / "outputs"
cikti_klasoru.mkdir(exist_ok=True)

cikti_yolu = cikti_klasoru / "etiketli_ornekler.png"
plt.savefig(cikti_yolu, dpi=150)
print("\nSonuç kaydedildi:", cikti_yolu)

plt.show()