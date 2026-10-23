import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

proje = Path(__file__).resolve().parent
veri = proje / "data" / "seaclear_yolo"
cikti = proje / "outputs" / "seaclear_yolo_kontrol"
cikti.mkdir(parents=True, exist_ok=True)

siniflar = [
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber",
]
renkler = ["orange", "cyan", "lime", "magenta"]
rastgele = random.Random(42)

for grup in ["train", "val"]:
    resimler = {
        yol.stem: yol
        for yol in (veri / "images" / grup).iterdir()
        if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    adaylar = {i: [] for i in range(len(siniflar))}

    for etiket_yolu in sorted(
        (veri / "labels" / grup).glob("*.txt")
    ):
        satirlar = etiket_yolu.read_text().splitlines()
        bulunanlar = {
            int(satir.split()[0])
            for satir in satirlar if satir.strip()
        }

        for sinif_id in bulunanlar:
            adaylar[sinif_id].append(etiket_yolu)

    fig, eksenler = plt.subplots(4, 2, figsize=(16, 18))

    for sinif_id, ad in enumerate(siniflar):
        secilenler = rastgele.sample(
            adaylar[sinif_id],
            min(2, len(adaylar[sinif_id]))
        )

        for sutun in range(2):
            eksen = eksenler[sinif_id, sutun]
            eksen.axis("off")

            if sutun >= len(secilenler):
                continue

            etiket_yolu = secilenler[sutun]
            resim_yolu = resimler[etiket_yolu.stem]
            resim = cv2.imread(str(resim_yolu))

            if resim is None:
                raise ValueError(f"Görüntü okunamadı: {resim_yolu}")

            h, w = resim.shape[:2]
            eksen.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))

            for satir in etiket_yolu.read_text().splitlines():
                if not satir.strip():
                    continue

                parcalar = satir.split()
                cid = int(parcalar[0])
                xc, yc, bw, bh = map(float, parcalar[1:])

                x = (xc - bw / 2) * w
                y = (yc - bh / 2) * h

                eksen.add_patch(Rectangle(
                    (x, y), bw * w, bh * h,
                    edgecolor=renkler[cid],
                    facecolor="none",
                    linewidth=2
                ))

                eksen.text(
                    x, y, siniflar[cid],
                    fontsize=8,
                    color="black",
                    bbox=dict(
                        facecolor=renkler[cid],
                        alpha=0.8,
                        edgecolor="none"
                    )
                )

            eksen.set_title(
                f"Aranan: {ad} | {resim_yolu.stem}",
                fontsize=10
            )
            eksen.set_xlim(-0.5, w - 0.5)
            eksen.set_ylim(h - 0.5, -0.5)

    fig.suptitle(f"YOLO etiket kontrolü — {grup}", fontsize=16)
    fig.tight_layout()

    yol = cikti / f"{grup}_kontrol.png"
    fig.savefig(yol, dpi=130)
    plt.close(fig)
    print("Kaydedildi:", yol)