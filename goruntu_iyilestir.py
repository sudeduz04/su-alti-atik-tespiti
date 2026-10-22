from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# 1. Görüntü klasörünü bul.
proje = Path(__file__).resolve().parent
goruntu_klasoru = (
    proje / "data" / "dataset" / "material_version" / "train"
)

goruntuler = sorted(
    yol for yol in goruntu_klasoru.rglob("*")
    if yol.is_file()
    and yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not goruntuler:
    raise FileNotFoundError("Görüntü klasöründe fotoğraf bulunamadı.")

# Farklı fotoğraf için 0 değerini değiştirebilirsin.
goruntu_yolu = goruntuler[0]
goruntu = cv2.imread(str(goruntu_yolu))

if goruntu is None:
    raise ValueError(f"Görüntü okunamadı: {goruntu_yolu}")

# 2. Kenarları korumaya çalışarak hafif yumuşatma uygula.
filtrelenmis = cv2.bilateralFilter(
    goruntu,
    d=5,
    sigmaColor=25,
    sigmaSpace=25
)

# 3. Filtrelenmiş görüntüyü LAB renk uzayına dönüştür.
lab = cv2.cvtColor(filtrelenmis, cv2.COLOR_BGR2LAB)

# L: açıklık, a ve b: renk bilgileri
l, a, b = cv2.split(lab)

# 4. Yalnızca L kanalına düşük şiddetli CLAHE uygula.
clahe = cv2.createCLAHE(
    clipLimit=1.2,
    tileGridSize=(8, 8)
)

l_islenmis = clahe.apply(l)

# 5. Kanalları birleştir ve BGR'ye dönüştür.
lab_islenmis = cv2.merge((l_islenmis, a, b))
islenmis = cv2.cvtColor(lab_islenmis, cv2.COLOR_LAB2BGR)

# 6. Üç aşamayı yan yana göster.
asamalar = [
    ("Orijinal", goruntu),
    ("Bilateral filtre", filtrelenmis),
    ("Bilateral + CLAHE (1.2)", islenmis)
]

fig, eksenler = plt.subplots(1, 3, figsize=(16, 5))

for eksen, (baslik, resim) in zip(eksenler, asamalar):
    rgb = cv2.cvtColor(resim, cv2.COLOR_BGR2RGB)

    eksen.imshow(rgb)
    eksen.set_title(baslik)
    eksen.axis("off")

fig.suptitle(goruntu_yolu.name)
fig.tight_layout()

# 7. Sonucu ayrı dosyalara kaydet; orijinali değiştirme.
cikti_klasoru = proje / "outputs"
cikti_klasoru.mkdir(exist_ok=True)

sonuc_yolu = (
    cikti_klasoru / f"{goruntu_yolu.stem}_bilateral_clahe.png"
)

if not cv2.imwrite(str(sonuc_yolu), islenmis):
    raise OSError("İşlenmiş görüntü kaydedilemedi.")

karsilastirma_yolu = (
    cikti_klasoru / f"{goruntu_yolu.stem}_karsilastirma.png"
)

fig.savefig(karsilastirma_yolu, dpi=150)

print("İşlenen fotoğraf:", goruntu_yolu.name)
print("İşlenmiş görüntü:", sonuc_yolu)
print("Karşılaştırma:", karsilastirma_yolu)

plt.show()