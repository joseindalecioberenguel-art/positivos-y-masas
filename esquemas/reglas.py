"""Interpretación automática (sin IA y sin coste) del esquema trazado.

A partir de las redes de cables y de los textos leídos:
  - raíles 30/15 = positivo; 31 = masa;
  - cada rótulo de fusible (F11 15A, MF5 60A, SB3 30A...) se asocia al cable que
    sale de él, que se marca como positivo "tras fusible";
  - se nombran los componentes (A20b, M28...) y los puntos de masa (G03...);
  - se redacta una explicación con plantillas.
"""
from __future__ import annotations

import re
from collections import defaultdict

import cv2
import numpy as np

from .textos import (COLORES_DE, RE_AMPERIOS, RE_COLOR_CABLE, RE_COMPONENTE, RE_FUS_JUNTO, RE_FUSIBLE,
                     RE_MASA, Token, descripciones_componentes, normalizar_codigo)
from .trazado import Trazado

BORNES_POSITIVOS = {"30", "15", "75", "87", "50", "30a", "15a"}
BORNES_MASA = {"31"}


def _esc(tr):
    return max(0.6, tr.escala_trazo / 3.8)


def _segmentos_verticales(red, esc):
    segs = []
    for pl in red.polilineas:
        for (x1, y1), (x2, y2) in zip(pl, pl[1:]):
            if abs(x1 - x2) <= 3 and abs(y1 - y2) >= 6 * esc:
                segs.append(((x1 + x2) / 2, min(y1, y2), max(y1, y2)))
    return segs


def _extremos(red, con_direccion=False):
    """Extremos libres de una red (puntos de grado 1 del grafo de polilíneas)."""
    grado = defaultdict(int)
    pos = {}
    for pl in red.polilineas:
        if len(pl) < 2:
            continue
        for p, q in ((pl[0], pl[1]), (pl[-1], pl[-2])):
            k = (round(p[0] / 3), round(p[1] / 3))
            grado[k] += 1
            d = np.array([p[0] - q[0], p[1] - q[1]], float)
            n = np.linalg.norm(d)
            pos[k] = (p, d / n if n else d)
    sal = [pos[k] for k, g in grado.items() if g == 1]
    return sal if con_direccion else [p for p, _ in sal]


class Interprete:
    def __init__(self, tr: Trazado, tokens: list[Token], texto_pdf: str = ""):
        self.tr = tr
        self.tokens = tokens
        self.esc = _esc(tr)
        alturas = [t.y1 - t.y0 for t in tokens if len(t.texto) >= 2]
        # escala del texto (rótulos de ~10 px = 1): independiente del grosor de línea
        self.et = float(np.clip(np.median(alturas) / 10.0, 0.6, 3.0)) if alturas else self.esc
        self.desc = descripciones_componentes(texto_pdf or "")
        self.en_leyenda = set()           # índices de tokens que forman parte de la leyenda
        for cod, d in self._leyenda_imagen().items():
            self.desc.setdefault(cod, d)
        self.tokens_dibujo = [t for i, t in enumerate(self.tokens) if i not in self.en_leyenda]
        self._nombres_cajas()

    # --------------------------------------------------------------- leyenda
    def _leyenda_imagen(self) -> dict:
        """Lee leyendas dentro de la imagen: 'J104 - Unidad de control del ABS'."""
        toks = self.tokens
        d = {}
        for i, t in enumerate(toks):
            txt = t.texto.strip()
            if not (txt == "-" or (txt.startswith("-") and len(txt) > 1 and txt[1].isalpha())):
                continue
            h = max(4.0, t.y1 - t.y0)
            # código a la izquierda del guion (el más alineado verticalmente)
            cod, mejor_cod = None, None
            for j, u in enumerate(toks):
                if j == i or u.x1 > t.x0 + 2 or t.x0 - u.x1 > 8 * h or abs(u.cy - t.cy) > 1.6 * h:
                    continue
                c = normalizar_codigo(u.texto)
                if re.fullmatch(r"[A-Z]{0,3}\d{1,4}[a-z]{0,4}|[A-Z]{1,3}", c or ""):
                    clave = (abs(u.cy - t.cy), -u.x1)
                    if cod is None or clave < mejor_cod:
                        cod, mejor_cod = j, clave
            if cod is None:
                continue
            # descripción a la derecha, misma línea
            resto = sorted((u for j, u in enumerate(toks) if j != i and u.x0 >= t.x0 and
                            abs(u.cy - t.cy) <= 0.6 * h and u.x0 - t.x1 < 60 * h), key=lambda u: u.x0)
            palabras = [t.texto[1:]] if t.texto != "-" else []
            ult = t.x1
            for u in resto:
                if u.x0 - ult > 4 * h:
                    break
                palabras.append(u.texto)
                ult = u.x1
            desc = " ".join(p for p in palabras if p).strip(" ,.")
            if len(desc) < 3:
                continue
            c = normalizar_codigo(toks[cod].texto)
            d.setdefault(c, desc)
            if re.fullmatch(r"8\d{2,3}", c):          # el OCR lee B163 como 8163
                d.setdefault("B" + c[1:], desc)
            self.en_leyenda.update({i, cod})
            self.en_leyenda.update(j for j, u in enumerate(toks) if u in resto[:len(palabras)])
        # leyenda de colores "br = marrón": no son rótulos de cables
        for i, t in enumerate(toks):
            if t.texto.strip() == "=" or t.texto.strip().startswith("="):
                h = max(4.0, t.y1 - t.y0)
                for j, u in enumerate(toks):
                    if abs(u.cy - t.cy) <= 0.7 * h and -6 * h <= u.cx - t.cx <= 8 * h:
                        self.en_leyenda.add(j)
                self.en_leyenda.add(i)
        return d

    def _es_masa(self, desc: str) -> bool:
        return bool(re.search(r"\bmasa\b|ground|masse|\bgnd\b", desc, re.I))

    def _es_positivo(self, desc: str):
        """Devuelve el borne (30, 15...) si la descripción es de una conexión positiva."""
        if re.search(r"positiv|\+\s*30|\+\s*15|plus", desc, re.I):
            m = re.search(r"\((30|15a?|75|87|50)\)", desc)
            return m.group(1) if m else "+"
        m = re.search(r"\((30|15a?|75)\)", desc)
        if m and re.search(r"conexi[oó]n|rosca|perno", desc, re.I):
            return m.group(1)
        return None

    def red_cercana(self, x, y, radio, excluir=()):
        """Red cuyo píxel está más cerca de (x, y) dentro del radio."""
        mapa = self.tr.etiquetas
        H, W = mapa.shape
        r = int(radio)
        x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
        sub = mapa[y0:min(H, int(y) + r + 1), x0:min(W, int(x) + r + 1)]
        ys, xs = np.nonzero(sub)
        if not len(ys):
            return None, None
        d = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
        for k in np.argsort(d):
            rid = int(sub[ys[k], xs[k]])
            if rid in excluir or d[k] > r * r:
                continue
            # descartar el círculo que rodea al propio rótulo (no es un cable)
            bx, by, bw, bh = self.tr.redes[rid].mascara_bbox if rid in self.tr.redes else (0, 0, 9e9, 9e9)
            if bw <= 2.2 * radio / 3.5 * 1.6 and bh <= 2.2 * radio / 3.5 * 1.6 and \
                    bx - 2 <= x <= bx + bw + 2 and by - 2 <= y <= by + bh + 2:
                excluir = set(excluir) | {rid}
                continue
            return rid, (int(xs[k] + x0), int(ys[k] + y0))
        return None, None

    def colores_de_redes(self) -> dict:
        """Código de color (sw, br, rt/ws...) leído junto a cada red."""
        col = defaultdict(list)
        for t in self.tokens_dibujo:
            txt = t.texto.strip().lower().replace("i", "/") if re.fullmatch(r"[a-z]{2}i[a-z]{2}", t.texto.strip()) \
                else t.texto.strip().lower()
            if not RE_COLOR_CABLE.match(txt):
                continue
            h = max(4.0, t.y1 - t.y0)
            rid, _ = self.red_cercana(t.cx, t.cy, 3.0 * h)
            if rid:
                col[rid].append(txt)
        return {rid: max(set(v), key=v.count) for rid, v in col.items()}

    def usa_codigos_aleman(self) -> bool:
        txt = " ".join(t.texto.lower() for t in self.tokens)
        return ("marron" in txt or "marrón" in txt or "braun" in txt) and \
            sum(1 for t in self.tokens if RE_COLOR_CABLE.match(t.texto.strip().lower())) >= 4

    # ------------------------------------------------------------ componentes
    def _nombres_cajas(self):
        """Asigna cada rótulo tipo A20b / M28 a la caja de componente más cercana."""
        self.caja_nombre = {}
        mejor = {}
        fus = [t for t in self.tokens_dibujo if RE_FUSIBLE.match(normalizar_codigo(t.texto))
               or RE_FUS_JUNTO.match(t.texto)]
        for t in self.tokens_dibujo:
            txt = normalizar_codigo(t.texto)
            h = max(4.0, t.y1 - t.y0)
            if any(abs(f.cx - t.cx) <= 2.5 * h and 0 < t.cy - f.cy <= 2.2 * h for f in fus):
                continue                      # texto bajo un fusible (amperaje, "CAL3"...)
            en_ley = txt in self.desc and not self._es_masa(self.desc[txt]) and not self._es_positivo(self.desc[txt])
            if not (RE_COMPONENTE.match(txt) or (en_ley and len(txt) >= 2)) or RE_FUSIBLE.match(txt) \
                    or re.match(r"^X\d+$", txt) or (RE_MASA.match(txt) and txt.upper().startswith("G")) \
                    or re.match(r"^T\d+[a-z]{0,3}$", txt) or re.fullmatch(r"\d+", txt):
                continue
            if txt in self.desc and re.search(r"conector", self.desc[txt], re.I):
                continue
            for cid, (x, y, w, h) in self.tr.cajas_rect.items():
                dx = max(x - t.cx, 0, t.cx - (x + w)); dy = max(y - t.cy, 0, t.cy - (y + h))
                d = float(np.hypot(dx, dy))
                if d <= 30 * self.et and (cid not in mejor or d < mejor[cid][0]):
                    mejor[cid] = (d, txt)
        self.caja_nombre = {cid: v[1] for cid, v in mejor.items()}

    def caja_en(self, x, y, radio=None):
        """Id de la caja de componente que toca el punto (o None)."""
        r = int(radio if radio is not None else 12 * self.esc)
        lab = self.tr.cajas_lab
        H, W = lab.shape
        x, y = int(x), int(y)
        sub = lab[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
        ids = sub[sub > 0]
        if not len(ids):
            return None
        vals, cuentas = np.unique(ids, return_counts=True)
        return int(vals[np.argmax(cuentas)])

    def nombre(self, cid):
        n = self.caja_nombre.get(cid)
        if not n:
            return None
        d = self.desc.get(n)
        return f"{n} ({d})" if d else n

    def caja_delante(self, p, d, alcance=None):
        """Caja de componente en la prolongación del cable desde su extremo."""
        lab = self.tr.cajas_lab
        H, W = lab.shape
        alcance = int(alcance or 22 * self.esc)
        for k in range(0, alcance + 1):
            for lat in (0, -2, 2):
                x = int(round(p[0] + d[0] * k - d[1] * lat)); y = int(round(p[1] + d[1] * k + d[0] * lat))
                if 0 <= x < W and 0 <= y < H and lab[y, x]:
                    return int(lab[y, x])
        return None

    def componentes_de_red(self, rid, excluir=(), alcance=None):
        red = self.tr.redes[rid]
        vistos = []
        for p, d in _extremos(red, con_direccion=True):
            cid = self.caja_delante(p, d, alcance)
            if cid and cid not in excluir and cid not in vistos:
                vistos.append(cid)
        return vistos

    # ---------------------------------------------------------------- raíles
    def bornes_railes(self):
        bornes = {}
        for r in self.tr.railes:
            mejor = None
            for t in self.tokens_dibujo:
                txt = t.texto.strip().rstrip(".")
                if txt.lower() not in BORNES_POSITIVOS | BORNES_MASA:
                    continue
                if abs(t.cy - r.y) > 16 * self.esc:
                    continue
                d = min(abs(t.cx - r.x0), abs(t.cx - r.x1))
                if d <= 110 * self.esc and (mejor is None or d < mejor[0]):
                    mejor = (d, txt)
            bornes[r.red_id] = mejor[1] if mejor else ""
        return bornes

    # -------------------------------------------------------------- fusibles
    def fusibles(self):
        """Lista de (nombre, x_rótulo, y_rótulo, token) de los fusibles leídos."""
        salida = []
        usados = set()
        toks = self.tokens_dibujo
        for i, t in enumerate(toks):
            txt = normalizar_codigo(t.texto) if not RE_FUS_JUNTO.match(t.texto) else t.texto
            m = RE_FUS_JUNTO.match(txt)
            if m:
                salida.append((f"{m.group(1).upper()} {m.group(2).upper()}", t))
                continue
            if not RE_FUSIBLE.match(txt) or txt.upper().startswith("S") and len(txt) < 3:
                continue
            amp = None
            for j, u in enumerate(toks):
                if j == i or j in usados or not RE_AMPERIOS.match(u.texto.strip()):
                    continue
                dx = u.cx - t.cx; dy = u.cy - t.cy
                # amperaje debajo o a la derecha del nombre
                if -6 * self.et <= dy <= 20 * self.et and -14 * self.et <= dx <= 40 * self.et:
                    d = abs(dx) + abs(dy)
                    if amp is None or d < amp[0]:
                        amp = (d, j, u)
            if amp:
                usados.add(amp[1])
                nombre = f"{txt.upper()} {amp[2].texto.strip().upper()}"
                x0 = min(t.x0, amp[2].x0); y0 = min(t.y0, amp[2].y0)
                x1 = max(t.x1, amp[2].x1); y1 = max(t.y1, amp[2].y1)
                salida.append((nombre, Token(nombre, x0, y0, x1, y1)))
            elif txt.upper().startswith(("F", "MF", "SB", "EF")) and len(txt) >= 2:
                salida.append((txt.upper(), t))
        if self.usa_codigos_aleman():
            # en VAG la letra F es un conmutador (F34, F9); los fusibles son SA..SF
            salida = [(n, t) for n, t in salida
                      if re.match(r"^S[A-F]\d", n) or re.search(r"\d+A\b", n)
                      and not re.match(r"^F\d", n) or self._es_fusible_leyenda(n.split()[0])]
        return salida

    def _es_fusible_leyenda(self, cod):
        d = self.desc.get(cod, "")
        return bool(re.search(r"fusible|fuse|sicherung", d, re.I))

    def red_de_fusible(self, tok: Token, excluir: set):
        """Cable que sale del fusible: tramo vertical que empieza junto al símbolo."""
        e = self.et
        ax, ay = tok.x0 - 8 * e, tok.cy
        mejor = None
        for rid, red in self.tr.redes.items():
            if rid in excluir:
                continue
            for x, y0, y1 in _segmentos_verticales(red, self.esc):
                dx = abs(x - ax)
                if dx > 13 * e:
                    continue
                dy = min(abs(y0 - ay), abs(y1 - ay))
                if y0 <= ay <= y1:
                    dy = 0
                if dy > 80 * e:
                    continue
                score = dx * 1.5 + dy
                if mejor is None or score < mejor[0]:
                    mejor = (score, rid, x)
        return (mejor[1], mejor[2]) if mejor else (None, None)

    # ------------------------------------------------------------ masas
    def nombre_union(self, x, y):
        mejor = None
        for t in self.tokens_dibujo:
            txt = re.sub(r"[^A-Za-z0-9]", "", t.texto)
            for m in re.finditer(r"[A-Za-z]{1,3}\d{1,3}[a-z]?", txt):
                parte = m.group(0)
                if not RE_MASA.match(parte):
                    continue
                frac = (m.start() + m.end()) / 2 / max(1, len(txt))
                cx = t.x0 + (t.x1 - t.x0) * frac
                d = abs(cx - x) + abs(t.cy - y) * 0.5
                if abs(t.cy - y) <= 22 * self.esc and d <= 26 * self.esc and (mejor is None or d < mejor[0]):
                    mejor = (d, parte)
        return mejor[1] if mejor else ""

    def ramas_de_masa(self, rail_idx):
        """Para cada unión con el raíl 31: componentes que toman masa por esa rama."""
        r = self.tr.railes[rail_idx]
        mapa = (self.tr.etiquetas == r.red_id).astype(np.uint8)
        y = int(round(r.y)); banda = int(round(self.tr.escala_trazo + 3 * self.esc))
        mapa[max(0, y - banda):y + banda + 1, :] = 0
        n, lab = cv2.connectedComponents(mapa, connectivity=8)
        red = self.tr.redes[r.red_id]
        ext_d = _extremos(red, con_direccion=True)
        ext = [p for p, _ in ext_d]
        dirs = {(int(p[0]), int(p[1])): d for p, d in ext_d}
        ramas = {}
        for (ri, rid, x, yy) in self.tr.uniones_rail:
            if ri != rail_idx:
                continue
            ids = set()
            for sentido in (-1, 1):
                yv = y + sentido * (banda + 2)
                if 0 <= yv < lab.shape[0]:
                    fila = lab[yv, max(0, x - 3):x + 4]
                    ids.update(int(v) for v in fila[fila > 0])
            comps = []
            for p in ext:
                px, py = int(p[0]), int(p[1])
                if 0 <= py < lab.shape[0] and 0 <= px < lab.shape[1]:
                    sub = lab[max(0, py - 2):py + 3, max(0, px - 2):px + 3]
                    if ids & set(int(v) for v in sub[sub > 0]):
                        cid = self.caja_delante(p, dirs[(px, py)])
                        if cid and cid not in comps:
                            comps.append(cid)
            ramas[x] = comps
        return ramas

    # ---------------------------------------------------------- resultado
    def interpretar(self) -> dict:
        tr = self.tr
        bornes = self.bornes_railes()
        res = {"positivos": [], "masas": [], "fusibles": [], "puntos_masa": [], "avisos": [],
               "railes": [{"red_id": k, "borne": v or "otro"} for k, v in bornes.items()],
               "_borne_rail": bornes}
        masa_ids = {rid for rid, b in bornes.items() if b in BORNES_MASA}
        rail_ids = set(bornes)

        # positivos de raíl
        for rid, b in bornes.items():
            if b.lower() in BORNES_POSITIVOS:
                # en los raíles solo cuenta lo que entra directamente en la caja
                comps = [self.nombre(c) for c in self.componentes_de_red(rid, alcance=8 * self.esc)]
                comps = [c for c in comps if c]
                res["positivos"].append({
                    "red_id": rid, "tipo": "+30 permanente" if b == "30" else f"+{b}",
                    "origen": f"Borne {b}" + (" (batería)" if b == "30" else ""),
                    "alimenta": ", ".join(comps)})

        # fusibles y sus salidas
        ya = {p["red_id"] for p in res["positivos"]}
        frases_fus = []
        for nombre, tok in self.fusibles():
            rid, x = self.red_de_fusible(tok, rail_ids | masa_ids)
            caja = self.caja_en(tok.cx, tok.cy, radio=4)
            donde = self.caja_nombre.get(caja) if caja else None
            alimenta = ""
            if rid:
                comps = [self.nombre(c) for c in self.componentes_de_red(rid, excluir=(caja,) if caja else ())]
                comps = [c for c in comps if c]
                alimenta = ", ".join(comps)
                if rid not in ya:
                    res["positivos"].append({"red_id": rid, "tipo": "tras fusible",
                                             "origen": nombre + (f" (en {donde})" if donde else ""),
                                             "alimenta": alimenta})
                    ya.add(rid)
            fx = x if x is not None else tok.x0 - 8 * self.esc
            res["fusibles"].append({"nombre": nombre + (f" ({donde})" if donde else ""),
                                    "x": fx, "y": tok.cy, "ancho": 12 * self.esc, "alto": 26 * self.esc,
                                    "alimenta": alimenta})
            if alimenta:
                frases_fus.append(f"{nombre}{' de ' + donde if donde else ''} alimenta a {alimenta}")

        # masas
        frases_masa = []
        for i, r in enumerate(tr.railes):
            if bornes.get(r.red_id) not in BORNES_MASA:
                continue
            ramas = self.ramas_de_masa(i)
            nombres_pm = []
            for (ri, rid, x, y) in tr.uniones_rail:
                if ri != i:
                    continue
                nm = self.nombre_union(x, y)
                desc = self.desc.get(nm, "")
                comps = [self.nombre(c) for c in ramas.get(x, [])]
                comps = [c for c in comps if c]
                res["puntos_masa"].append({"nombre": nm, "x": x, "y": y, "ubicacion": desc,
                                           "componentes": ", ".join(comps)})
                nombres_pm.append(nm or f"x={x}")
                if comps:
                    frases_masa.append(f"{', '.join(comps)} a {nm or 'masa'}" + (f" ({desc[0].lower() + desc[1:]})" if desc else ""))
            res["masas"].append({"red_id": r.red_id, "punto_masa": ", ".join(nombres_pm),
                                 "componentes": "; ".join(f"{p['nombre']}: {p['componentes']}"
                                                          for p in res["puntos_masa"] if p["componentes"])})

        # conexiones rotuladas con códigos de la leyenda (estilo VAG/Erwin):
        # "Punto de masa..." / "Conexión a masa..." / "Conexión positiva (15)..."
        pos_ids = {p["red_id"] for p in res["positivos"]}
        masa_red = {m["red_id"]: m for m in res["masas"]}
        vistos_cod = {p["nombre"] for p in res["puntos_masa"] if p.get("nombre")}
        railes_ids = {r.red_id for r in tr.railes}
        for t in self.tokens_dibujo:
            cod = normalizar_codigo(t.texto)
            desc = self.desc.get(cod)
            if not desc or cod in vistos_cod or RE_FUSIBLE.match(cod):
                continue
            if cod in BORNES_POSITIVOS | BORNES_MASA and tr.railes:
                continue                      # rótulo de un raíl ya tratado
            h = max(4.0, t.y1 - t.y0)
            if self._es_masa(desc):
                rid, p = self.red_cercana(t.cx, t.cy, 3.5 * h, excluir=pos_ids)
                if not rid or rid in railes_ids:
                    continue
                vistos_cod.add(cod)
                comps = [c for c in (self.nombre(c) for c in self.componentes_de_red(rid)) if c]
                res["puntos_masa"].append({"nombre": cod, "x": p[0], "y": p[1], "ubicacion": desc,
                                           "componentes": ", ".join(comps)})
                if rid in masa_red:
                    masa_red[rid]["punto_masa"] += f", {cod}"
                else:
                    masa_red[rid] = {"red_id": rid, "punto_masa": cod, "componentes": ", ".join(comps)}
                    res["masas"].append(masa_red[rid])
                if comps:
                    frases_masa.append(f"{', '.join(comps)} a {cod} ({desc[0].lower() + desc[1:]})")
            else:
                b = self._es_positivo(desc)
                if not b:
                    continue
                rid, p = self.red_cercana(t.cx, t.cy, 3.5 * h, excluir=set(masa_red))
                if not rid or rid in pos_ids:
                    continue
                vistos_cod.add(cod)
                pos_ids.add(rid)
                comps = [c for c in (self.nombre(c) for c in self.componentes_de_red(rid)) if c]
                tipo = "+30 permanente" if b == "30" else ("+15 con contacto" if b.startswith("15") else "tras fusible")
                res["positivos"].append({"red_id": rid, "tipo": tipo, "origen": f"{cod} ({desc})",
                                         "alimenta": ", ".join(comps)})

        # código de colores alemán: el cable marrón (br) es masa
        if self.usa_codigos_aleman():
            for rid, c in self.colores_de_redes().items():
                if c == "br" and rid not in masa_red and rid not in pos_ids:
                    comps = [c_ for c_ in (self.nombre(x) for x in self.componentes_de_red(rid)) if c_]
                    masa_red[rid] = {"red_id": rid, "punto_masa": "cable marrón (br)",
                                     "componentes": ", ".join(comps)}
                    res["masas"].append(masa_red[rid])

        # explicación
        partes = []
        pos30 = [p for p in res["positivos"] if p["tipo"].startswith("+30")]
        if pos30:
            dest = pos30[0]["alimenta"]
            partes.append("El positivo permanente (borne 30) viene directamente de la batería"
                          + (f" y llega a {dest}." if dest else "."))
        pos15 = [p for p in res["positivos"] if p["tipo"].startswith("+15")]
        if pos15:
            partes.append("Hay además un positivo con contacto (borne 15).")
        if frases_fus:
            partes.append("Tras los fusibles: " + "; ".join(frases_fus) + ".")
        elif res["fusibles"]:
            partes.append(f"Se han leído {len(res['fusibles'])} fusibles, pero no se ha podido seguir "
                          "con seguridad el cable que sale de cada uno.")
        if frases_masa:
            partes.append("Masas: " + "; ".join(frases_masa) + ".")
        elif res["puntos_masa"]:
            partes.append(f"La masa (borne 31) se cierra en {len(res['puntos_masa'])} puntos: "
                          + ", ".join(p['nombre'] or '?' for p in res['puntos_masa']) + ".")
        if not tr.railes and not res["masas"]:
            res["avisos"].append("No se han encontrado raíles 30/31 ni puntos de masa rotulados.")
        if not res["fusibles"] and not res["positivos"]:
            res["avisos"].append("No se ha leído ningún fusible ni alimentación en esta página.")
        n_masas_sin_punto = sum(1 for m in res["masas"] if m["punto_masa"] == "cable marrón (br)")
        if n_masas_sin_punto:
            partes_extra = f"Hay {n_masas_sin_punto} cable(s) marrón(es) (br) que, según el código de colores, son masa."
        else:
            partes_extra = ""
        if partes_extra:
            partes.append(partes_extra)
        res["explicacion"] = "\n".join(partes) or "No se han podido identificar positivos ni masas."
        return res


def interpretar(tr: Trazado, tokens: list[Token], texto_pdf: str = "") -> dict:
    return Interprete(tr, tokens, texto_pdf).interpretar()
