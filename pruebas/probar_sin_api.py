"""Prueba completa sin gastar API: usa una respuesta de Claude guardada.

    python pruebas/probar_sin_api.py ruta/al/esquemaAireC3.pdf
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esquemas.pipeline import analizar_pdf  # noqa: E402

pdf = Path(sys.argv[1])
sim = json.loads((Path(__file__).parent / "respuesta_simulada_c3.json").read_text(encoding="utf-8"))
res = analizar_pdf(pdf.read_bytes(), usar_ia=True, respuesta_simulada=sim)
salida = pdf.with_name(pdf.stem + "_prueba.pdf")
salida.write_bytes(res.pdf)
print("Imágenes analizadas:", [(r.clave, [p + 1 for p in r.paginas]) for r in res.imagenes])
print("Guardado:", salida)
