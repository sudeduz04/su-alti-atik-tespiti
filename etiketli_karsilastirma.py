import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 1. Dosya yolları
proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "dataset" / "material_version"
goruntu_klasoru = veri_klasoru / "train"

# Az önce incelediğimiz fotoğrafı adıyla seçiyoruz.
dosya_adi = "vid_000555_frame0000041.jpg"

# 2. Etiket dosyasını oku.
with (veri_klasoru / "instances_train_trashcan.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

siniflar = {
    sinif["id"]: sinif["name"]
    for sinif in veri["categories"]
}

# Fotoğrafın JSON içindeki kaydını bul.
bilgi = next(
    (
        kayit for kayit in veri["images"]
        if Path(kayit["file_name"]).name == dosya_adi
    ),
    None
)

if bilgi is None:
    raise ValueError(f"Fotoğrafın etiket kaydı bulunamadı: {dosya_adi}")

# Fotoğrafı klasör içinde bul.
goruntu_yolu = next(goruntu_klasoru.rglob(dosya_adi), None)

if goruntu_yolu is None:
    raise FileNotFoundError(f"Fotoğraf bulunamadı: {dosya_adi}")

goruntu = cv2.imread(str(goruntu_yolu))

if goruntu is None:
    raise ValueError(f"Fotoğraf okunamadı: {goruntu_yolu}")

# Bu fotoğrafa ait tüm etiketleri al.
etiketler = [
    etiket for etiket in veri["annotations"]
    if etiket["image_id"] == bilgi["id"]
]

print("Fotoğraf:", dosya_adi)
print("Etiketlenmiş nesne sayısı:", len(etiketler))

for etiket in etiketler:
    print("-", siniflar[etiket["category_id"]])

# 3. Önceki uygulamadaki işlemleri uygula.
filtrelenmis = cv2.bilateralFilter(
    goruntu, d=5, sigmaColor=25, sigmaSpace=25
)

lab = cv2.cvtColor(filtrelenmis, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)

clahe = cv2.createCLAHE(
    clipLimit=1.2,
    tileGridSize=(8, 8)
)

l_islenmis = clahe.apply(l)
lab_islenmis = cv2.merge((l_islenmis, a, b))
islenmis = cv2.cvtColor(lab_islenmis, cv2.COLOR_LAB2BGR)

# Etiket koordinatlarının görüntüyle uyumlu olduğunu kontrol et.
yukseklik, genislik = goruntu.shape[:2]

if (genislik, yukseklik) != (bilgi["width"], bilgi["height"]):
    raise ValueError("Görüntü boyutu ile etiketlerdeki boyut uyuşmuyor.")

# 4. Aynı etiketleri iki görüntüye de çiz.
fig, eksenler = plt.subplots(1, 2, figsize=(15, 6))

asamalar = [
    ("Orijinal + hazır etiketler", goruntu),
    ("Bilateral + CLAHE + hazır etiketler", islenmis)
]

for eksen, (baslik, resim) in zip(eksenler, asamalar):
    eksen.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))

    for etiket in etiketler:
        x, y, kutu_genisligi, kutu_yuksekligi = etiket["bbox"]
        sinif_adi = siniflar[etiket["category_id"]]

        # Atıklar sarı, diğer etiketli nesneler açık mavi.
        renk = "yellow" if "trash" in sinif_adi.lower() else "cyan"

        kutu = Rectangle(
            (x, y),
            kutu_genisligi,
            kutu_yuksekligi,
            linewidth=2,
            edgecolor=renk,
            facecolor="none"
        )
        eksen.add_patch(kutu)

        eksen.text(
            x,
            max(0, y - 4),
            sinif_adi,
            fontsize=8,
            color="black",
            backgroundcolor=renk
        )

    # Kutuların görüntü sınırlarını değiştirmesini engelle.
    eksen.set_xlim(-0.5, genislik - 0.5)
    eksen.set_ylim(yukseklik - 0.5, -0.5)
    eksen.set_title(baslik)
    eksen.axis("off")

fig.suptitle(dosya_adi)
fig.tight_layout()

# 5. Karşılaştırmayı kaydet.
cikti_klasoru = proje / "outputs"
cikti_klasoru.mkdir(exist_ok=True)

cikti_yolu = (
    cikti_klasoru / f"{goruntu_yolu.stem}_etiketli_karsilastirma.png"
)

fig.savefig(cikti_yolu, dpi=150)
print("Karşılaştırma kaydedildi:", cikti_yolu)

plt.show()