from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# 1. Görüntülerin bulunduğu klasörü belirle.
proje_klasoru = Path(__file__).resolve().parent
goruntu_klasoru = (
    proje_klasoru / "data" / "dataset" / "material_version" / "train"
)

# 2. Klasördeki JPG ve PNG görüntülerini bul.
goruntuler = sorted(
    yol for yol in goruntu_klasoru.rglob("*")
    if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not goruntuler:
    raise FileNotFoundError(f"Görüntü bulunamadı: {goruntu_klasoru}")

# 3. İlk görüntüyü oku.
goruntu_yolu = goruntuler[0]
goruntu = cv2.imread(str(goruntu_yolu))

if goruntu is None:
    raise ValueError(f"Görüntü okunamadı: {goruntu_yolu}")

# 4. Görüntünün özelliklerini öğren.
yukseklik, genislik, kanal_sayisi = goruntu.shape

print("Dosya adı:", goruntu_yolu.name)
print("Yükseklik:", yukseklik, "piksel")
print("Genişlik:", genislik, "piksel")
print("Renk kanalı sayısı:", kanal_sayisi)
print("Sol üst pikselin BGR değerleri:", goruntu[0, 0])

# 5. Gösterim için BGR renk sırasını RGB'ye dönüştür.
goruntu_rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)

# 6. Görüntünün gri tonlamalı hâlini oluştur.
goruntu_gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)

# 7. İki görüntüyü yan yana göster.
fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))

eksenler[0].imshow(goruntu_rgb)
eksenler[0].set_title("Orijinal görüntü")
eksenler[0].axis("off")

eksenler[1].imshow(goruntu_gri, cmap="gray", vmin=0, vmax=255)
eksenler[1].set_title("Gri tonlamalı görüntü")
eksenler[1].axis("off")

plt.tight_layout()
plt.show()