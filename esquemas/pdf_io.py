"""Lectura de páginas del PDF y conversión píxel -> coordenadas de página."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymupdf


@dataclass
class FuentePagina:
    """Imagen a analizar de una página y cómo volver a la página."""
    pagina: int                # índice (0-based)
    imagen: np.ndarray         # RGB uint8
    modo: str                  # "raster" (imagen incrustada) o "render" (página renderizada)
    clave: str                 # para no analizar dos veces la misma imagen
    matriz: pymupdf.Matrix     # píxel -> página (coordenadas SIN rotar)
    fraccion_visible: float    # parte de la imagen que se ve en la página
    visible: pymupdf.Rect | None = None  # zona de la página donde se ve la imagen (sin rotar)


def _imagen_rgb(doc: pymupdf.Document, xref: int) -> np.ndarray:
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha or pix.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr[:, :, :3].copy()


def fuentes_del_documento(doc: pymupdf.Document, paginas=None, lado_render: int = 3000):
    """Devuelve una FuentePagina por cada página indicada.

    - Si la página es básicamente una imagen grande (esquema escaneado o
      exportado como imagen, como HGS), se analiza la imagen original a su
      resolución nativa, que es más nítida que un renderizado.
    - Si no, se renderiza la página entera (esquemas vectoriales).
    """
    paginas = range(len(doc)) if paginas is None else paginas
    fuentes = []
    cache_img = {}
    for pno in paginas:
        page = doc[pno]
        area_pag = abs(page.rect)
        mejor = None
        for info in page.get_images(full=True):
            xref = info[0]
            try:
                rects = page.get_image_rects(xref, transform=True)
            except Exception:
                continue
            for rect, mat in rects:
                vis = abs(rect & page.cropbox)  # parte visible (coords sin rotar)
                total = abs(rect)
                if total <= 0:
                    continue
                if mejor is None or vis > mejor[2]:
                    mejor = (xref, mat, vis, total, rect)
        n_dibujos = len(page.get_drawings()) if mejor is None or mejor[2] < 0.25 * area_pag else 0

        if mejor is not None and mejor[2] >= 0.25 * area_pag and n_dibujos < 400:
            xref, mat, vis, total, rect = mejor
            if xref not in cache_img:
                cache_img[xref] = _imagen_rgb(doc, xref)
            img = cache_img[xref]
            h, w = img.shape[:2]
            # píxel (u, v) -> cuadrado unidad -> página (PyMuPDF ya entrega la
            # transformación con el origen arriba a la izquierda)
            m = pymupdf.Matrix(1 / w, 0, 0, 1 / h, 0, 0) * mat
            zona = pymupdf.Rect(rect) & page.cropbox
            # recortes (clip) que limitan la imagen, p. ej. vistas ampliadas
            try:
                for it in page.get_drawings(extended=True):
                    sc = it.get("scissor") if it.get("type") == "clip" else None
                    if sc is not None and abs(sc & zona) > 0.05 * abs(zona) and abs(sc & zona) < abs(zona):
                        zona = zona & sc
            except Exception:
                pass
            fuentes.append(FuentePagina(pno, img, "raster", f"img{xref}", m, abs(zona) / total, zona))
        else:
            zoom = lado_render / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
            # píxel -> página mostrada (rotada) -> página sin rotar
            m = pymupdf.Matrix(1 / zoom, 1 / zoom) * page.derotation_matrix
            fuentes.append(FuentePagina(pno, img, "render", f"pag{pno}", m, 1.0, pymupdf.Rect(page.cropbox)))
    return fuentes


def texto_del_documento(doc: pymupdf.Document, max_chars: int = 8000) -> str:
    """Texto plano del PDF (leyendas de componentes, títulos...)."""
    partes = []
    for i, page in enumerate(doc):
        t = page.get_text("text").strip()
        if t:
            partes.append(f"--- Página {i + 1} ---\n{t}")
    texto = "\n".join(partes)
    return texto[:max_chars]


def palabras_cerca(page: pymupdf.Page, rect_unrot: pymupdf.Rect):
    """Palabras de la capa de texto dentro de un rectángulo (coords sin rotar)."""
    salida = []
    for w in page.get_text("words"):
        r = pymupdf.Rect(w[:4]) * page.derotation_matrix  # words vienen en coords mostradas
        if r.intersects(rect_unrot):
            salida.append(w[4])
    return salida
