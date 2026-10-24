import json
import random
from pathlib import Path
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

proje = Path(__file__).resolve().parent
klasor = proje / "data" / "seaclear"
cikti = proje / "outputs" / "seaclear_inceleme"
cikti.mkdir(parents=True, exist_ok=True)

with (klasor / "dataset.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

hedef_siniflar = [
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber"
]

siniflar = {
    sinif["id"]: sinif["name"]
    for sinif in veri["categories"]
}

goruntu_bilgileri = {
    bilgi["id"]: bilgi
    for bilgi in veri["images"]
}

# JSON yalnızca "1.jpg" gibi dosya adları içeriyor.
# Bu yüzden bütün alt klasörlerdeki dosyaları indeksliyoruz.
dosyalar = defaultdict(list)

for yol in klasor.rglob("*"):
    if yol.is_file() and yol.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:
        dosyalar[yol.name].append(yol)

etiketler = defaultdict(list)
sinif_goruntuleri = defaultdict(set)

for etiket in veri["annotations"]:
    etiketler[etiket["image_id"]].append(etiket)

    ad = siniflar[etiket["category_id"]]
    if ad in hedef_siniflar:
        sinif_goruntuleri[ad].add(etiket["image_id"])

rastgele = random.Random(42)

for hedef_sinif in hedef_siniflar:
    adaylar = sorted(sinif_goruntuleri[hedef_sinif])

    if not adaylar:
        print("Örnek bulunamadı:", hedef_sinif)
        continue

    secilenler = rastgele.sample(adaylar, min(4, len(adaylar)))

    fig, eksenler = plt.subplots(2, 2, figsize=(14, 9))

    for eksen in eksenler.flat:
        eksen.axis("off")

    for eksen, goruntu_id in zip(eksenler.flat, secilenler):
        bilgi = goruntu_bilgileri[goruntu_id]
        dosya_adi = Path(bilgi["file_name"]).name

        # Önce JSON'daki tam göreli yolu dene.
        dogrudan_yol = klasor / bilgi["file_name"]

        if dogrudan_yol.is_file():
            yol = dogrudan_yol
        else:
            eslesenler = dosyalar.get(dosya_adi, [])

            if len(eslesenler) != 1:
                raise ValueError(
                    f"{dosya_adi} için {len(eslesenler)} dosya bulundu. "
                    "Doğru görüntüyü seçebilmek için yolları kontrol etmeliyiz."
                )

            yol = eslesenler[0]

        resim = cv2.imread(str(yol))

        if resim is None:
            raise ValueError(f"Görüntü okunamadı: {yol}")

        h, w = resim.shape[:2]

        if (w, h) != (bilgi["width"], bilgi["height"]):
            raise ValueError(f"Görüntü boyutu uyuşmuyor: {yol}")

        eksen.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))

        # Yalnızca incelenen sınıfın hazır kutularını çiz.
        for etiket in etiketler[goruntu_id]:
            if siniflar[etiket["category_id"]] != hedef_sinif:
                continue

            x, y, bw, bh = etiket["bbox"]

            eksen.add_patch(
                Rectangle(
                    (x, y), bw, bh,
                    edgecolor="yellow",
                    facecolor="none",
                    linewidth=2
                )
            )

        eksen.set_title(
            yol.relative_to(klasor).as_posix(),
            fontsize=9
        )
        eksen.set_xlim(-0.5, w - 0.5)
        eksen.set_ylim(h - 0.5, -0.5)

    fig.suptitle(f"Hazır etiketler: {hedef_sinif}")
    fig.tight_layout()

    sonuc_yolu = cikti / f"{hedef_sinif}.png"
    fig.savefig(sonuc_yolu, dpi=150)
    plt.close(fig)

    print("Kaydedildi:", sonuc_yolu)
    print("Bu sınıfı içeren görüntü:", len(adaylar))