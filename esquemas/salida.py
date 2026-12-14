"""Dibujo de positivos y masas sobre el PDF original y página de explicación."""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pymupdf

from .pdf_io import FuentePagina
from .trazado import Trazado

ROJO = (0.86, 0.0, 0.0)
ROJO_CLARO = (1.0, 0.25, 0.25)
AZUL_RAIL = (0.0, 0.35, 0.85)
AZUL = (0.0, 0.30, 0.95)        # masas


def _k(m: pymupdf.Matrix) -> float:
    """Puntos de página por píxel de imagen."""
    return float(np.sqrt(abs(m.a * m.d - m.b * m.c)))


def _pt(p, m):
    return pymupdf.Point(p[0], p[1]) * m


def _caja_texto(page, p_img, m, txt, tam, anclaje="izq", dy=0.0):
    pv = _pt(p_img, m) * page.rotation_matrix
    ancho = pymupdf.get_text_length(txt, fontname="hebo", fontsize=tam)
    if anclaje == "centro":
        pv = pymupdf.Point(pv.x - ancho / 2, pv.y)
    elif anclaje == "der":
        pv = pymupdf.Point(pv.x - ancho, pv.y)
    pv = pymupdf.Point(pv.x, pv.y + dy)
    return pv, pymupdf.Rect(pv.x - 1.5, pv.y - tam * 0.9, pv.x + ancho + 1.5, pv.y + tam * 0.3)


class Rotulador:
    """Coloca rótulos evitando que se pisen entre sí."""

    def __init__(self, page):
        self.page = page
        # el texto propio del PDF (pies de figura, títulos) también cuenta como ocupado
        self.ocupados = []
        for w in page.get_text("words"):
            r = pymupdf.Rect(w[:4]) * page.rotation_matrix
            r.normalize()
            if r.width * r.height < 4000:
                self.ocupados.append(r)

    def poner(self, opciones, m, txt, tam, color=ROJO):
        """opciones: lista de (p_img, anclaje). Prueba cada una y desplaza si choca."""
        mejor = None
        for dy_paso in (0, 1, -1, 2, -2, 3):
            for p_img, anclaje in opciones:
                pv, r = _caja_texto(self.page, p_img, m, txt, tam, anclaje, dy=dy_paso * tam * 1.15)
                if not any(r.intersects(o) for o in self.ocupados):
                    mejor = (pv, r)
                    break
            if mejor:
                break
        if mejor is None:
            mejor = _caja_texto(self.page, opciones[0][0], m, txt, tam, opciones[0][1])
        pv, r = mejor
        self.ocupados.append(r)
        dr = self.page.derotation_matrix
        self.page.draw_rect(r * dr, color=None, fill=(1, 1, 1), fill_opacity=0.85, overlay=True)
        self.page.insert_text(pv * dr, txt, fontname="hebo", fontsize=tam, color=color,
                              rotate=self.page.rotation, overlay=True)


def _texto(page: pymupdf.Page, p_img, m, txt, tam, color=ROJO, fondo=True, anclaje="izq"):
    """Escribe texto horizontal en pantalla (respetando la rotación de la página)."""
    pv, _ = _caja_texto(page, p_img, m, txt, tam, anclaje)
    ancho = pymupdf.get_text_length(txt, fontname="hebo", fontsize=tam)
    if fondo:
        r = pymupdf.Rect(pv.x - 1.5, pv.y - tam * 0.9, pv.x + ancho + 1.5, pv.y + tam * 0.3)
        page.draw_rect(r * page.derotation_matrix, color=None, fill=(1, 1, 1), fill_opacity=0.85, overlay=True)
    page.insert_text(pv * page.derotation_matrix, txt, fontname="hebo", fontsize=tam,
                     color=color, rotate=page.rotation, overlay=True)


def _recortar_segmento(p, q, r: pymupdf.Rect):
    """Liang-Barsky: recorta el segmento p-q al rectángulo r. Devuelve (p', q') o None."""
    x0, y0, x1, y1 = p.x, p.y, q.x, q.y
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - r.x0), (dx, r.x1 - x0), (-dy, y0 - r.y0), (dy, r.y1 - y0)):
        if pp == 0:
            if qq < 0:
                return None
            continue
        t = qq / pp
        if pp < 0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    return pymupdf.Point(x0 + t0 * dx, y0 + t0 * dy), pymupdf.Point(x0 + t1 * dx, y0 + t1 * dy)


def _polilinea_recortada(puntos, r):
    """Divide una polilínea (en coords de página) en trozos dentro de r."""
    trozos, actual = [], []
    for a, b in zip(puntos, puntos[1:]):
        seg = _recortar_segmento(a, b, r)
        if seg is None:
            if len(actual) >= 2:
                trozos.append(actual)
            actual = []
            continue
        pa, pb = seg
        if actual and abs(actual[-1] - pa) < 1e-6:
            actual.append(pb)
        else:
            if len(actual) >= 2:
                trozos.append(actual)
            actual = [pa, pb]
        if abs(pb - b) > 1e-6:          # se sale por el final
            trozos.append(actual)
            actual = []
    if len(actual) >= 2:
        trozos.append(actual)
    return trozos


def _hueco_libre(img: np.ndarray, w: int, h: int, m: pymupdf.Matrix, page: pymupdf.Page):
    """Busca un rectángulo vacío (sin tinta) para la leyenda, preferiblemente abajo a la derecha."""
    H, W = img.shape[:2]
    if w >= W or h >= H:
        return None
    no_blanco = (img.min(axis=2) < 235).astype(np.int32)
    ii = np.pad(no_blanco.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    paso = max(4, min(w, h) // 6)
    pagina = getattr(page, "_zona_visible", None) or page.cropbox
    mejores = []
    for y in range(H - h - 4, 4, -paso):
        for x in range(W - w - 4, 4, -paso):
            s = ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]
            if s == 0:
                esquinas = [_pt((x, y), m), _pt((x + w, y + h), m)]
                if all(pagina.contains(q) for q in esquinas):
                    mejores.append((-(y + x * 0.3), x, y))
    if not mejores:
        return None
    _, x, y = min(mejores)
    return x, y


def dibujar_en_pagina(page: pymupdf.Page, fuente: FuentePagina, tr: Trazado, res: dict,
                      leyenda: bool = True):
    m = fuente.matriz
    k = _k(m)
    zona = fuente.visible or page.cropbox
    page._zona_visible = zona

    def dentro(p_img):
        return zona.contains(_pt(p_img, m))

    def trazos(rid):
        red = tr.redes.get(rid)
        if not red:
            return []
        sal = []
        for pl in red.polilineas:
            if len(pl) >= 2:
                sal.extend(_polilinea_recortada([_pt(p, m) for p in pl], zona))
        return sal
    g = tr.escala_trazo
    pos_ids = {p["red_id"] for p in res.get("positivos", [])}
    masa_ids = {p["red_id"] for p in res.get("masas", [])}

    # --- positivos: trazo ancho semitransparente (efecto rotulador)
    sh = page.new_shape()
    for rid in pos_ids:
        for pl in trazos(rid):
            sh.draw_polyline(pl)
    sh.finish(color=ROJO_CLARO, width=max(1.2, 2.8 * g * k), stroke_opacity=0.5,
              lineCap=1, lineJoin=1, closePath=False)
    sh.commit(overlay=True)

    # --- masas: trazo discontinuo azul
    sh = page.new_shape()
    for rid in masa_ids:
        for pl in trazos(rid):
            sh.draw_polyline(pl)
    d = max(1.5, 3.2 * g * k)
    sh.finish(color=AZUL, width=max(0.8, 1.35 * g * k), dashes=f"[{d:.2f} {d * 0.75:.2f}] 0",
              stroke_opacity=0.95, closePath=False)
    sh.commit(overlay=True)

    tam = min(9.0, max(4.0, 4.6 * g * k))   # tamaño de letra de los rótulos
    rot = Rotulador(page)

    # --- raíles: círculo en el extremo izquierdo con su borne
    for r in tr.railes:
        borne = res.get("_borne_rail", {}).get(r.red_id, "")
        if not borne:
            continue
        c = (r.x0 + 2, r.y)
        rad = 7 * g
        if not dentro(c):
            continue
        col = AZUL if borne == "31" else ROJO
        page.draw_circle(_pt(c, m), rad * k, color=col, width=max(0.8, 0.5 * g * k), overlay=True)
        etiqueta = {"30": "+30", "15": "+15", "31": "MASA 31"}.get(borne, borne)
        if r.red_id in pos_ids or r.red_id in masa_ids:
            rot.poner([((c[0] + rad + 2, r.y - rad - 2), "izq"), ((c[0] + rad + 2, r.y + rad + 8), "izq")],
                      m, etiqueta, tam, color=col)

    # --- fusibles
    for f in res.get("fusibles", []) or []:
        x, y = f.get("x"), f.get("y")
        if x is None or y is None:
            continue
        if not dentro((x, y)):
            continue
        w = max(f.get("ancho") or 0, 10 * g * 0.5); h = max(f.get("alto") or 0, 18 * g * 0.5)
        r0 = pymupdf.Rect(_pt((x - w / 2 - 2, y - h / 2 - 2), m), _pt((x + w / 2 + 2, y + h / 2 + 2), m))
        r0.normalize()
        page.draw_rect(r0, color=ROJO, width=max(0.7, 0.45 * g * k), overlay=True)
        rot.poner([((x - w / 2 - 2, y - h / 2 - 4), "der"), ((x + w / 2 + 2, y - h / 2 - 4), "izq"),
                   ((x - w / 2 - 2, y + h / 2 + 10), "der"), ((x + w / 2 + 2, y + h / 2 + 10), "izq")],
                  m, "+" + str(f.get("nombre", "F")), tam * 0.9)

    # --- puntos de masa
    for pm in res.get("puntos_masa", []) or []:
        x, y = pm.get("x"), pm.get("y")
        if x is None or y is None:
            continue
        rad = 7 * g
        if not dentro((x, y)):
            continue
        page.draw_circle(_pt((x, y), m), rad * k, color=AZUL, width=max(0.8, 0.5 * g * k), overlay=True)
        rot.poner([((x, y + rad + 4 * g), "centro"), ((x, y - rad - 2 * g), "centro")],
                  m, f"MASA {pm.get('nombre', '')}".strip(), tam * 0.9, color=AZUL)

    # --- leyenda
    if leyenda:
        lw_pt, lh_pt = 175.0, 44.0
        w_px, h_px = int(lw_pt / k), int(lh_pt / k)
        mg = int(8 * g)
        hueco = _hueco_libre(fuente.imagen, w_px + 2 * mg, h_px + 2 * mg, m, page)
        if hueco:
            x, y = hueco[0] + mg, hueco[1] + mg
            rv = pymupdf.Rect(_pt((x, y), m) * page.rotation_matrix, _pt((x + w_px, y + h_px), m) * page.rotation_matrix)
            rv.normalize()
            _leyenda(page, rv)


def _leyenda(page: pymupdf.Page, rv: pymupdf.Rect):
    """Leyenda en coordenadas visibles (rv)."""
    dr = page.derotation_matrix
    page.draw_rect(rv * dr, color=ROJO, fill=(1, 1, 1), width=0.8, overlay=True)
    x0, y0 = rv.x0 + 8, rv.y0 + 14
    # positivo
    page.draw_line(pymupdf.Point(x0, y0 - 3) * dr, pymupdf.Point(x0 + 34, y0 - 3) * dr, color=ROJO_CLARO,
                   width=5, stroke_opacity=0.5, overlay=True)
    page.insert_text(pymupdf.Point(x0 + 42, y0) * dr, "Positivos (+30, +15 y tras fusible)",
                     fontname="hebo", fontsize=7.5, color=ROJO, rotate=page.rotation, overlay=True)
    y1 = y0 + 17
    page.draw_line(pymupdf.Point(x0, y1 - 3) * dr, pymupdf.Point(x0 + 34, y1 - 3) * dr, color=AZUL,
                   width=1.8, dashes="[4 3] 0", overlay=True)
    page.insert_text(pymupdf.Point(x0 + 42, y1) * dr, "Masas (31)", fontname="hebo", fontsize=7.5,
                     color=AZUL, rotate=page.rotation, overlay=True)


# ------------------------------------------------------------------ informe
def _li(items):
    return "".join(f"<li>{i}</li>" for i in items)


def _codigo(t: str) -> str:
    return t.strip().split(" ")[0].strip("(),.;").upper()


def agrupar_positivos(pos: list) -> list:
    """Une en una sola fila los positivos que vienen del mismo sitio (p. ej. dos cables
    del mismo fusible) y quita componentes repetidos, dejando la versión con descripción."""
    grupos = {}
    for p in pos:
        clave = (str(p.get("tipo", "")).strip().lower(), _codigo(str(p.get("origen", ""))) + "|" +
                 " ".join(str(p.get("origen", "")).split()[1:2]).upper())
        g = grupos.setdefault(clave, {"tipo": p.get("tipo", ""), "origen": p.get("origen", ""), "_items": {}})
        if len(str(p.get("origen", ""))) > len(str(g["origen"])):
            g["origen"] = p.get("origen", "")
        partes = [t.strip() for t in str(p.get("alimenta", "")).replace(";", ",").split(",") if t.strip()]
        # las descripciones entre paréntesis pueden llevar comas: se vuelven a unir
        items, buf = [], ""
        for t in partes:
            buf = f"{buf}, {t}" if buf else t
            if buf.count("(") <= buf.count(")"):
                items.append(buf); buf = ""
        if buf:
            items.append(buf)
        import re as _re
        caja = _re.search(r"\(en ([^)\s]+)\)", str(g["origen"]))
        for t in items:
            c = _codigo(t)
            if caja and c == caja.group(1).upper():
                continue   # la propia caja donde está el fusible no es un destino
            if c not in g["_items"] or len(t) > len(g["_items"][c]):
                g["_items"][c] = t
    return [{"tipo": g["tipo"], "origen": g["origen"], "alimenta": ", ".join(g["_items"].values())}
            for g in grupos.values()]


def pagina_informe(doc: pymupdf.Document, titulo_esquema: str, paginas: list, res: dict,
                   con_ia: bool, modelo: str = ""):
    """Añade al final una página A4 con la explicación."""
    e = html.escape
    pos = res.get("positivos", [])
    mas = res.get("masas", [])
    fus = res.get("fusibles", [])
    pms = res.get("puntos_masa", [])
    avisos = res.get("avisos", []) or []

    def tabla(filas, cab):
        if not filas:
            return "<p><i>Ninguno detectado.</i></p>"
        h = "".join(f"<th>{e(c)}</th>" for c in cab)
        b = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in f) + "</tr>" for f in filas)
        return f"<table><tr>{h}</tr>{b}</table>"

    filas_pos = [(p.get("tipo", ""), p.get("origen", ""), p.get("alimenta", "")) for p in agrupar_positivos(pos)]
    filas_mas = [(p.get("punto_masa", ""), p.get("componentes", "")) for p in mas]
    filas_fus = [(f.get("nombre", ""), f.get("alimenta", "")) for f in fus]
    filas_pm = [(p.get("nombre", ""), p.get("ubicacion", "")) for p in pms]

    pie = ("Análisis generado con IA (" + e(modelo) + ") sobre el trazado automático de cables."
           if con_ia else
           "Análisis automático y gratuito: trazado de cables por visión artificial y lectura de "
           "rótulos con OCR, sin enviar el esquema a ningún servicio externo.")

    cuerpo = f"""
    <h1>Positivos y masas</h1>
    <p class="sub">{e(titulo_esquema)} &middot; páginas {e(', '.join(str(p + 1) for p in paginas))}
    &middot; {datetime.now():%d/%m/%Y %H:%M}</p>
    <h2>Explicación</h2>
    {''.join(f"<p>{e(par)}</p>" for par in res.get('explicacion', '').split(chr(10)) if par.strip())}
    <h2>Positivos</h2>{tabla(filas_pos, ['Tipo', 'Viene de', 'Alimenta a'])}
    <h2>Fusibles implicados</h2>{tabla(filas_fus, ['Fusible', 'Alimenta a'])}
    <h2>Masas</h2>{tabla(filas_mas, ['Punto de masa', 'Componentes'])}
    <h2>Puntos de masa</h2>{tabla(filas_pm, ['Punto', 'Ubicación'])}
    {'<h2>A revisar</h2><ul>' + _li(e(a) for a in avisos) + '</ul>' if avisos else ''}
    <p class="pie">{pie} Revisa siempre el resultado con el esquema original antes de medir
    o intervenir en el vehículo.</p>
    """
    css = """
    * { font-family: sans-serif; }
    h1 { font-size: 18pt; color: #b00000; margin: 0 0 2pt 0; }
    h2 { font-size: 11.5pt; color: #b00000; margin: 10pt 0 3pt 0; }
    p, li, td, th { font-size: 9.5pt; line-height: 1.35; }
    .sub { color: #555; font-size: 8.5pt; margin-top: 0; }
    table { border-collapse: collapse; width: 100%; }
    th { background: #f3d6d6; text-align: left; padding: 2pt 4pt; }
    td { border-bottom: 0.5pt solid #ddd; padding: 2pt 4pt; vertical-align: top; }
    .pie { color: #666; font-size: 8pt; margin-top: 12pt; }
    """
    page = doc.new_page(width=595, height=842)
    rect = pymupdf.Rect(48, 48, 547, 800)
    resto, _ = page.insert_htmlbox(rect, cuerpo, css=css, scale_low=0.6)
    return page
