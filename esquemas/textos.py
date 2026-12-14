"""Lectura de los textos del esquema (rótulos de fusibles, componentes, masas...).

Fuentes, por orden de preferencia:
  1. La capa de texto del PDF, si el esquema es vectorial (exacta y gratis).
  2. OCR con RapidOCR (red neuronal ligera, local y gratuita) sobre la imagen.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

_MOTOR = None


@dataclass
class Token:
    texto: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    def distancia(self, x, y):
        dx = max(self.x0 - x, 0, x - self.x1)
        dy = max(self.y0 - y, 0, y - self.y1)
        return float(np.hypot(dx, dy))


def _motor():
    global _MOTOR
    if _MOTOR is None:
        from rapidocr_onnxruntime import RapidOCR
        _MOTOR = RapidOCR()
    return _MOTOR


def hay_ocr() -> bool:
    try:
        _motor()
        return True
    except Exception:
        return False


def ocr_imagen(img_rgb: np.ndarray) -> list[Token]:
    """OCR de la imagen completa. Amplía la imagen si el texto es pequeño."""
    h, w = img_rgb.shape[:2]
    f = 2.0 if max(h, w) < 2600 else (1.5 if max(h, w) < 4000 else 1.0)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if f != 1.0:
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    # Se lee por trozos: con la imagen entera el OCR llega a usar más de 1 GB de memoria y
    # el servidor gratuito se cae. Los trozos se solapan mucho a lo ancho (la mitad) para que
    # cada línea de texto quepa entera en alguno de ellos, y algo a lo alto.
    H, W = bgr.shape[:2]

    def posiciones(n, lado, solape):
        if n <= lado:
            return [0]
        return sorted(set(list(range(0, n - lado, lado - solape)) + [n - lado]))

    if H * W <= MAX_PX_DE_GOLPE:      # imagen pequeña: de una vez, como siempre
        ys, xs = [0], [0]
        alto_t, ancho_t = H, W
    else:
        ys = posiciones(H, ALTO_OCR, SOLAPE_ALTO)
        xs = posiciones(W, ANCHO_OCR, SOLAPE_ANCHO)
        alto_t, ancho_t = ALTO_OCR, ANCHO_OCR
    enteros, cortados = [], []
    for y0 in ys:
        for x0 in xs:
            trozo = bgr[y0:y0 + alto_t, x0:x0 + ancho_t]
            if trozo.size == 0 or trozo.min() > 200:      # trozo en blanco: nada que leer
                continue
            try:
                res, _ = _motor()(np.ascontiguousarray(trozo))
            except Exception:
                continue
            th, tw = trozo.shape[:2]
            for caja, texto, _conf in res or []:
                texto = texto.strip()
                if not texto:
                    continue
                cx = [p[0] for p in caja]; cy = [p[1] for p in caja]
                tok = Token(texto, (x0 + min(cx)) / f, (y0 + min(cy)) / f,
                            (x0 + max(cx)) / f, (y0 + max(cy)) / f)
                # ¿toca un borde interior del trozo? entonces puede estar cortado
                borde = 6
                corta = ((x0 > 0 and min(cx) < borde) or (y0 > 0 and min(cy) < borde)
                         or (x0 + tw < W and max(cx) > tw - borde) or (y0 + th < H and max(cy) > th - borde))
                (cortados if corta else enteros).append(tok)
    # los cortados solo se usan si ningún trozo vio ese texto entero (líneas muy largas);
    # entre varios cortados del mismo sitio se queda el más ancho
    cortados.sort(key=lambda t: -(t.x1 - t.x0))
    tokens = list(enteros)
    for t in cortados:
        if not any(_solapan(t, u) for u in tokens):
            tokens.append(t)
    return _sin_duplicados(_partir(tokens))


MAX_PX_DE_GOLPE = 3_000_000   # hasta aquí la memoria del OCR va sobrada
ALTO_OCR = 800        # >= 736 para que el detector no vuelva a ampliar el trozo
SOLAPE_ALTO = 260
ANCHO_OCR = 1500
SOLAPE_ANCHO = 750


def _solapan(a: Token, b: Token) -> bool:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if ix <= 0 or iy <= 0:
        return False
    return ix * iy > 0.3 * min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0))


def _sin_duplicados(palabras: list[Token]) -> list[Token]:
    """Quita las palabras leídas dos veces en trozos solapados (misma zona de la imagen).
    Si las dos lecturas difieren se queda la primera (la de su trozo, sin cortar)."""
    salida = []
    for t in palabras:
        if any(_iou(t, u) > 0.4 for u in salida):
            continue
        salida.append(t)
    return salida


def _iou(a: Token, b: Token) -> float:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if ix <= 0 or iy <= 0:
        return 0.0
    i = ix * iy
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i)


def _partir(tokens: list[Token]) -> list[Token]:
    """Separa en palabras los tokens con espacios (p. ej. 'F11 15A')."""
    salida = []
    for t in tokens:
        partes = t.texto.split()
        if len(partes) == 1:
            salida.append(t)
            continue
        total = sum(len(p) for p in partes) + len(partes) - 1
        pos = 0
        ancho = t.x1 - t.x0
        for p in partes:
            a = t.x0 + ancho * pos / total
            b = t.x0 + ancho * (pos + len(p)) / total
            salida.append(Token(p, a, t.y0, b, t.y1))
            pos += len(p) + 1
    return salida


def textos_pdf(page: pymupdf.Page, matriz_px_a_pagina: pymupdf.Matrix, ancho: int, alto: int) -> list[Token]:
    """Palabras de la capa de texto, pasadas a píxeles de la imagen analizada."""
    inv = ~matriz_px_a_pagina
    tokens = []
    for w in page.get_text("words"):
        r = pymupdf.Rect(w[:4])
        # las palabras vienen en coordenadas visibles; pasarlas a sin rotar
        r = r * page.derotation_matrix
        q = r * inv
        q.normalize()
        if q.x1 < 0 or q.y1 < 0 or q.x0 > ancho or q.y0 > alto:
            continue
        tokens.append(Token(w[4], q.x0, q.y0, q.x1, q.y1))
    return tokens


def leer(img_rgb: np.ndarray, page: pymupdf.Page | None, matriz, modo: str) -> list[Token]:
    """Textos del esquema en píxeles de la imagen."""
    h, w = img_rgb.shape[:2]
    tokens = []
    if page is not None and modo == "render":
        tokens = textos_pdf(page, matriz, w, h)
        utiles = [t for t in tokens if re.search(r"\d", t.texto)]
        if len(utiles) >= 15:            # esquema vectorial con texto real
            return tokens
    return tokens + ocr_imagen(img_rgb)


# ------------------------------------------------------------------ patrones
RE_FUSIBLE = re.compile(r"^(M?F|S[A-F]|FL|EF|IF|MAXI|FU|F/)\d{1,3}[A-Z]?$", re.I)
RE_AMPERIOS = re.compile(r"^\d{1,3}([.,]\d)?A$", re.I)
RE_FUS_JUNTO = re.compile(r"^((?:M?F|S[A-F]|EF|IF)\d{1,3})[-/]?(\d{1,3}A)$", re.I)
# códigos de color de cable (alemán, VAG/Erwin): sw, ws, rt, br, gn/ws...
COLORES_DE = {"sw": "negro", "ws": "blanco", "rt": "rojo", "ro": "rojo", "br": "marrón", "gn": "verde",
              "bl": "azul", "gr": "gris", "li": "lila", "vi": "violeta", "ge": "amarillo", "or": "naranja",
              "rs": "rosa", "hbl": "azul claro", "lgn": "verde claro", "bg": "beige"}
RE_COLOR_CABLE = re.compile(r"^(" + "|".join(COLORES_DE) + r")(/(" + "|".join(COLORES_DE) + r"))?$")
RE_COMPONENTE = re.compile(r"^[A-Z]{1,3}\d{1,4}[a-z]{0,4}$")
RE_MASA = re.compile(r"^(G|M|E|GND|MP|W)\d{1,4}[a-z]?$", re.I)


def normalizar_codigo(txt: str) -> str:
    """'s21ig' -> 'S21ig', '$B4' -> 'SB4' (errores típicos del OCR)."""
    txt = txt.replace("$", "S")
    txt = re.sub(r"[^A-Za-z0-9]", "", txt)
    if len(txt) >= 2 and txt[0].islower() and txt[1].isdigit():
        txt = txt[0].upper() + txt[1:]
    return txt


def descripciones_componentes(texto_pdf: str) -> dict:
    """Leyenda de componentes del PDF -> {'A20b': 'Centralita eléctrica central', ...}.

    Admite 'A20b Centralita...' en una línea o el código y la descripción en
    líneas consecutivas (como en HGS).
    """
    codigo = r"(?:[A-Z]{1,3}\d{1,4}[a-z]{0,4}|#\d+|\d{2})"
    d = {}
    lineas = [l.strip() for l in texto_pdf.splitlines() if l.strip()]
    for i, linea in enumerate(lineas):
        m = re.match(rf"^({codigo})\s+(.{{3,90}})$", linea)
        if m and not re.match(rf"^{codigo}$", m.group(2)):
            d.setdefault(m.group(1), m.group(2).strip())
            continue
        if re.fullmatch(codigo, linea) and i + 1 < len(lineas):
            sig = lineas[i + 1]
            if not re.fullmatch(codigo, sig) and 3 <= len(sig) <= 90 and re.search(r"[A-Za-záéíóúÁÉÍÓÚñÑ]{3}", sig):
                d.setdefault(linea, re.sub(r"\s*\(\d+\)$", "", sig))
    return d
