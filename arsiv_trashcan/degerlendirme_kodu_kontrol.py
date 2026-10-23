import inspect
from pathlib import Path

import ultralytics
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import ConfusionMatrix

proje = Path(__file__).resolve().parent

bolumler = [
    f"Ultralytics sürümü: {ultralytics.__version__}",
    f"Paket yolu: {ultralytics.__file__}",
    "\n--- DetectionValidator.update_metrics ---",
    inspect.getsource(DetectionValidator.update_metrics),
    "\n--- DetectionValidator._process_batch ---",
    inspect.getsource(DetectionValidator._process_batch),
    "\n--- ConfusionMatrix.process_batch ---",
    inspect.getsource(ConfusionMatrix.process_batch),
    "\n--- ConfusionMatrix.plot ---",
    inspect.getsource(ConfusionMatrix.plot),
]

cikti = proje / "degerlendirme_kodu.txt"
cikti.write_text("\n".join(bolumler), encoding="utf-8")

print("Kontrol dosyası oluşturuldu:", cikti)