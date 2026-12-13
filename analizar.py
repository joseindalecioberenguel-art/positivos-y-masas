"""Uso por línea de comandos.

Ejemplos:
    python analizar.py esquema.pdf                       # automático y gratuito
    python analizar.py captura.jpg -o marcado.pdf        # también imágenes
    python analizar.py esquema.pdf --ia                  # opcional: IA de Claude (ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from esquemas.ia import MODELO_POR_DEFECTO
from esquemas.pipeline import analizar_pdf


def paginas(texto: str | None):
    if not texto:
        return None
    sal = set()
    for t in texto.replace(" ", "").split(","):
        if "-" in t:
            a, b = t.split("-", 1)
            sal.update(range(int(a) - 1, int(b)))
        elif t:
            sal.add(int(t) - 1)
    return sorted(sal)


def main():
    ap = argparse.ArgumentParser(description="Marca positivos y masas en un esquema eléctrico en PDF.")
    ap.add_argument("entrada", help="PDF o imagen (JPG/PNG) del esquema")
    ap.add_argument("-o", "--salida", help="PDF de salida (por defecto <entrada>_positivos_y_masas.pdf)")
    ap.add_argument("-p", "--paginas", help="Páginas a analizar, p. ej. '2' o '2,5-6' (por defecto: automático)")
    ap.add_argument("--ia", action="store_true", help="Usar además la IA de Claude (de pago, con tu clave)")
    ap.add_argument("--sin-ia", action="store_true", help=argparse.SUPPRESS)  # compatibilidad
    ap.add_argument("--modelo", default=MODELO_POR_DEFECTO, help=f"Modelo de Claude (por defecto {MODELO_POR_DEFECTO})")
    ap.add_argument("--simulado", help=argparse.SUPPRESS)  # JSON de respuesta para pruebas
    a = ap.parse_args()

    entrada = Path(a.entrada)
    salida = Path(a.salida) if a.salida else entrada.with_name(entrada.stem + "_positivos_y_masas.pdf")
    simulado = json.loads(Path(a.simulado).read_text(encoding="utf-8")) if a.simulado else None
    usar_ia = (a.ia or simulado is not None) and not a.sin_ia
    clave = os.environ.get("ANTHROPIC_API_KEY")
    if usar_ia and not clave and simulado is None:
        sys.exit("Falta la clave: define la variable de entorno ANTHROPIC_API_KEY o quita --ia.")

    res = analizar_pdf(entrada.read_bytes(), paginas=paginas(a.paginas), usar_ia=usar_ia, api_key=clave,
                       modelo=a.modelo, progreso=lambda f, t: print(f"[{f * 100:3.0f}%] {t}"),
                       respuesta_simulada=simulado)
    salida.write_bytes(res.pdf)
    for av in res.avisos:
        print("Aviso:", av)
    for ri in res.imagenes:
        print(f"\nPáginas {', '.join(str(p + 1) for p in ri.paginas)}:")
        print(ri.resultado.get("explicacion", ""))
    print(f"\nGuardado: {salida}")


if __name__ == "__main__":
    main()
