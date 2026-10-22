import json
from pathlib import Path
from collections import defaultdict

proje = Path(__file__).resolve().parent
klasor = proje / "data" / "bolunmus"

# Her sınıfın hangi videolarda bulunduğunu tutar.
sinif_videolari = defaultdict(set)

for bolum in ["train", "val", "test"]:
    with (klasor / f"{bolum}.json").open(
        "r", encoding="utf-8"
    ) as dosya:
        veri = json.load(dosya)

    for sinif in veri["siniflar"]:
        sinif_videolari[sinif]  # Nesnesi olmayan sınıfları da listele.

    for goruntu in veri["goruntuler"]:
        for atik in goruntu["atiklar"]:
            sinif_videolari[atik["sinif"]].add(goruntu["video"])

print("SINIF BAŞINA FARKLI VİDEO SAYISI\n")

for sinif, videolar in sorted(sinif_videolari.items()):
    print(f"{sinif}: {len(videolar)} video")

    if len(videolar) <= 5:
        print("  Video adları:", ", ".join(sorted(videolar)))