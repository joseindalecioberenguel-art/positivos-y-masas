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
    try:
        res, _ = _motor()(bgr)
    except Exception:
        return []
    tokens = []
    for caja, texto, _conf in res or []:
        xs = [p[0] / f for p in caja]; ys = [p[1] / f for p in caja]
        texto = texto.strip()
        if texto:
            tokens.append(Token(texto, min(xs), min(ys), max(xs), max(ys)))
    return _partir(tokens)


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
