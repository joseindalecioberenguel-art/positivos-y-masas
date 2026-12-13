"""Trazado de cables en la imagen de un esquema eléctrico.

Separa los cables de los componentes, une los tramos que quedan cortados por
las etiquetas de cable escritas encima, y agrupa todo en "redes" (conjuntos de
cables unidos eléctricamente sin atravesar componentes). También detecta los
raíles horizontales largos (30, 15, 31...) y los puntos donde las redes tocan
cada raíl.

Todo se mide en píxeles de la imagen analizada.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------- estructuras
@dataclass
class Segmento:
    eje: int          # 0 = vertical, 1 = horizontal
    c: float          # coordenada fija (x si vertical, y si horizontal)
    a0: int           # inicio en el eje variable
    a1: int           # fin en el eje variable
    comp: int = 0     # componente conexa a la que pertenece


@dataclass
class Red:
    id: int
    mascara_bbox: tuple            # (x, y, w, h)
    polilineas: list               # lista de listas de (x, y)
    longitud: float
    colores: list                  # colores dominantes (nombres)
    extremos: list                 # puntos terminales (x, y)
    ancla: tuple                   # punto representativo para la etiqueta
    raiz: int = 0                  # etiqueta interna


@dataclass
class Rail:
    red_id: int
    y: float
    x0: int
    x1: int
    etiqueta: str = ""             # "30", "31", "15"... si se reconoce
    tipo: str = ""                 # "positivo", "masa" o ""


@dataclass
class Trazado:
    ancho: int
    alto: int
    redes: dict = field(default_factory=dict)     # id -> Red
    railes: list = field(default_factory=list)    # lista de Rail
    uniones_rail: list = field(default_factory=list)  # (rail_idx, red_id, x, y)
    escala_trazo: float = 2.0
    etiquetas: np.ndarray | None = None           # mapa píxel -> id de red (0 = nada)
    cajas_lab: np.ndarray | None = None           # mapa píxel -> id de cuerpo de componente
    cajas_rect: dict = field(default_factory=dict)  # id -> (x, y, w, h)


# -------------------------------------------------------------- máscaras base
def _mascaras(img: np.ndarray):
    """Devuelve (tinta, cajas) a partir de una imagen RGB uint8."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    V = hsv[:, :, 2].astype(np.float32) / 255.0
    tinta = ((V < 0.6) | ((S > 0.45) & (V > 0.25))).astype(np.uint8)
    # gris medio continuo (~175): los empalmes de VAG se dibujan así. Solo cuenta si forma
    # líneas largas, para no unir las líneas punteadas de pines de HGS (gris alternado).
    gris = ((V >= 0.6) & (V < 0.74) & (S < 0.12)).astype(np.uint8)
    largo = cv2.morphologyEx(gris, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8)) | \
        cv2.morphologyEx(gris, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
    tinta |= largo
    blanco = (V > 0.92) & (S < 0.10)
    relleno = ((~blanco) & (tinta == 0)).astype(np.uint8)

    # zonas rellenas grandes = cuerpos de componentes
    ro = cv2.morphologyEx(relleno, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ro, 8)
    grandes = np.zeros_like(relleno)
    idx = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 150]
    if idx:
        grandes[np.isin(lab, idx)] = 1
    grandes = cv2.morphologyEx(grandes, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(grandes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cajas = np.zeros_like(relleno)
    cv2.drawContours(cajas, cnts, -1, 1, -1)
    cajas = cv2.dilate(cajas, np.ones((5, 5), np.uint8))
    return tinta, cajas


def _tramos(m: np.ndarray, eje: int, minlen: int, max_grosor: float = 5.0):
    """Tramos rectos (verticales u horizontales) de longitud >= minlen."""
    a = m if eje == 0 else m.T
    a = np.ascontiguousarray(a)
    pad = np.zeros((1, a.shape[1]), a.dtype)
    d = np.diff(np.vstack([pad, a, pad]).astype(np.int8), axis=0)
    out = np.zeros_like(a)
    ys, xs = np.nonzero(d == 1)
    ye, xe = np.nonzero(d == -1)
    # np.nonzero recorre por filas: reordenar por columna para emparejar
    o1 = np.lexsort((ys, xs)); o2 = np.lexsort((ye, xe))
    ys, xs, ye = ys[o1], xs[o1], ye[o2]
    for s0, e0, x in zip(ys, ye, xs):
        if e0 - s0 >= minlen:
            out[s0:e0, x] = 1
    if eje == 1:
        out = out.T
    k, l, st, _ = cv2.connectedComponentsWithStats(out, 8)
    segs = []
    for i in range(1, k):
        bx, by, bw, bh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        ys_, xs_ = np.nonzero(l[by:by + bh, bx:bx + bw] == i)
        ys_ = ys_ + by; xs_ = xs_ + bx
        var = ys_ if eje == 0 else xs_
        fij = xs_ if eje == 0 else ys_
        grosor = len(var) / max(1, var.max() - var.min() + 1)
        if grosor > max_grosor:
            continue
        segs.append(Segmento(eje, float(np.median(fij)), int(var.min()), int(var.max())))
    return segs


# ---------------------------------------------------------- esqueleto -> líneas
_VEC = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def zhang_suen(m):
    """Adelgazamiento Zhang-Suen (igual que cv2.ximgproc.thinning) con numpy."""
    img = (m > 0).astype(np.uint8)
    img = np.pad(img, 1)
    while True:
        cambio = False
        for paso in (0, 1):
            P2 = img[:-2, 1:-1]; P3 = img[:-2, 2:]; P4 = img[1:-1, 2:]; P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]; P7 = img[2:, :-2]; P8 = img[1:-1, :-2]; P9 = img[:-2, :-2]
            vec = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            B = sum(v.astype(np.int16) for v in vec[:8])
            A = sum(((vec[i] == 0) & (vec[i + 1] == 1)).astype(np.int16) for i in range(8))
            if paso == 0:
                c1 = (P2 * P4 * P6) == 0; c2 = (P4 * P6 * P8) == 0
            else:
                c1 = (P2 * P4 * P8) == 0; c2 = (P2 * P6 * P8) == 0
            borrar = (img[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if borrar.any():
                img[1:-1, 1:-1][borrar] = 0
                cambio = True
        if not cambio:
            break
    return img[1:-1, 1:-1]


def _esqueleto(m: np.ndarray) -> np.ndarray:
    return zhang_suen(m).astype(np.uint8)


def _vecinos(sk):
    k = np.ones((3, 3), np.uint8)
    return cv2.filter2D(sk, -1, k, borderType=cv2.BORDER_CONSTANT) - sk


def _podar(sk: np.ndarray, largo: int, pasadas: int = 2) -> np.ndarray:
    """Elimina ramitas cortas (restos de letras pegadas al cable)."""
    sk = sk.copy()
    H, W = sk.shape
    for _ in range(pasadas):
        nb = _vecinos(sk) * sk
        extremos = np.argwhere(nb == 1)
        cambiado = False
        for y, x in extremos:
            camino = [(y, x)]
            py, px = -1, -1
            cy, cx = y, x
            while len(camino) <= largo:
                sig = None
                for dy, dx in _VEC:
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and (yy, xx) != (py, px) and (yy, xx) not in camino:
                        if sig is None:
                            sig = (yy, xx)
                        else:
                            sig = "bif"
                            break
                if sig is None or sig == "bif":
                    break
                if nb[sig] >= 3:          # llegamos a una bifurcación
                    sig = "bif"
                    break
                py, px = cy, cx
                cy, cx = sig
                camino.append(sig)
            if sig == "bif" and len(camino) < largo:
                for p in camino:
                    sk[p] = 0
                cambiado = True
        if not cambiado:
            break
    return sk


def _polilineas(sk: np.ndarray, eps: float = 1.5, minlen: float = 6.0):
    """Convierte un esqueleto en polilíneas simplificadas."""
    H, W = sk.shape
    sk = sk.copy()
    nb = _vecinos(sk) * sk
    nodos = (nb != 2) & (sk > 0)
    visit = np.zeros_like(sk, bool)
    lineas = []

    def seguir(y, x, dy, dx):
        pts = [(x, y)]
        cy, cx = y + dy, x + dx
        prev = (y, x)
        while True:
            pts.append((cx, cy))
            if nodos[cy, cx]:
                break
            visit[cy, cx] = True
            sig = None
            for ddy, ddx in _VEC:
                yy, xx = cy + ddy, cx + ddx
                if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and (yy, xx) != prev and not visit[yy, xx]:
                    sig = (yy, xx)
                    if nodos[yy, xx]:
                        break
            if sig is None:
                break
            prev = (cy, cx)
            cy, cx = sig
        return pts

    usados = set()
    for y, x in np.argwhere(nodos):
        for dy, dx in _VEC:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and not visit[yy, xx]:
                clave = (min((y, x), (yy, xx)), max((y, x), (yy, xx)))
                if nodos[yy, xx]:
                    if clave in usados:
                        continue
                    usados.add(clave)
                    lineas.append([(x, y), (xx, yy)])
                    continue
                lineas.append(seguir(y, x, dy, dx))
    # ciclos sin nodos
    for y, x in np.argwhere((sk > 0) & ~visit & ~nodos):
        if visit[y, x]:
            continue
        visit[y, x] = True
        for dy, dx in _VEC:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and not visit[yy, xx]:
                lineas.append(seguir(y, x, dy, dx))
                break

    salida = []
    for pts in lineas:
        a = np.array(pts, np.int32).reshape(-1, 1, 2)
        if len(pts) > 2:
            a = cv2.approxPolyDP(a, eps, False)
        p = [(int(q[0][0]), int(q[0][1])) for q in a]
        lon = sum(np.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]) for i in range(len(p) - 1))
        if lon >= minlen:
            salida.append(p)
    return _unir_polilineas(salida)


def _unir_polilineas(pls):
    """Fusiona polilíneas que comparten extremo y siguen la misma dirección."""
    return pls  # suficiente para dibujar; se deja simple a propósito


# ------------------------------------------------------------------- colores
_NOMBRES = [
    ("rojo", (220, 0, 0)), ("verde", (0, 200, 0)), ("verde oscuro", (0, 120, 0)),
    ("azul", (0, 0, 230)), ("amarillo", (250, 210, 0)), ("naranja", (255, 130, 0)),
    ("violeta", (130, 0, 160)), ("marrón", (130, 70, 20)), ("negro", (0, 0, 0)),
    ("gris", (128, 128, 128)), ("blanco/gris claro", (200, 200, 200)),
]


def _nombre_color(rgb):
    r = np.array(rgb, float)
    return min(_NOMBRES, key=lambda t: np.sum((np.array(t[1]) - r) ** 2))[0]


# -------------------------------------------------------------- análisis main
def analizar_imagen(img: np.ndarray, gap_max: int | None = None) -> Trazado:
    """Analiza una imagen RGB uint8 de un esquema y devuelve el trazado."""
    H, W = img.shape[:2]
    tinta, cajas = _mascaras(img)
    cables = (tinta & (1 - cajas)).astype(np.uint8)

    # grosor típico de trazo
    sk0 = _esqueleto(cables)
    dt = cv2.distanceTransform(cables, cv2.DIST_L2, 3)
    grosor = float(np.median(dt[sk0 > 0]) * 2) if sk0.any() else 2.0
    esc = min(3.0, max(0.6, grosor / 3.8))
    if gap_max is None:
        gap_max = int(round(58 * esc))
    minlen = int(round(15 * esc))

    n, lab, st, _ = cv2.connectedComponentsWithStats(cables, 8)

    def comp_de(seg: Segmento):
        if seg.eje == 0:
            x = int(round(seg.c)); y = (seg.a0 + seg.a1) // 2
        else:
            y = int(round(seg.c)); x = (seg.a0 + seg.a1) // 2
        # buscar un píxel de tinta cercano en la perpendicular
        for d in (0, 1, -1, 2, -2, 3, -3):
            yy, xx = (y, x + d) if seg.eje == 0 else (y + d, x)
            if 0 <= yy < H and 0 <= xx < W and lab[yy, xx]:
                return int(lab[yy, xx])
        return 0

    V = _tramos(cables, 0, minlen)
    Hs = _tramos(cables, 1, minlen)
    for s in V + Hs:
        s.comp = comp_de(s)

    # --- puentes a través de las etiquetas de cable
    puentes = []
    pequeno = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) < 14 * esc

    # componentes pegadas a un cuerpo de componente (pines y sus muñones)
    borde = cv2.dilate(cajas, np.ones((5, 5), np.uint8)) > 0
    toca_caja = np.zeros(n, bool)
    toca_caja[np.unique(lab[borde & (lab > 0)])] = True

    def extension(cid, a, sentido, eje, c):
        """Cuántos píxeles sigue la componente cid a lo largo del eje."""
        lim = H if eje == 0 else W
        k = 0
        while k < 40 * esc:
            aa = a + sentido * k
            if not (0 <= aa < lim):
                break
            fila = lab[aa, max(0, c - 2):c + 3] if eje == 0 else lab[max(0, c - 2):c + 3, aa]
            if not (fila == cid).any():
                break
            k += 1
        return k

    hueco_vacio_max = max(10.0, 4.0 * grosor)
    # lo que se cruza en el camino y mide menos que esto es un cable perpendicular: se salta
    ext_min = max(8 * esc, 8.0)

    def libre(p1, p2):
        (x1, y1), (x2, y2) = p1, p2
        # un hueco largo y totalmente vacío no es un rótulo: son dos cables distintos
        largo = abs(x2 - x1) + abs(y2 - y1)
        if largo > hueco_vacio_max:
            r_ = 4
            if x1 == x2:
                a, b = sorted((y1, y2))
                banda = tinta[a + 2:b - 1, max(0, x1 - r_):x1 + r_ + 1]
            elif y1 == y2:
                a, b = sorted((x1, x2))
                banda = tinta[max(0, y1 - r_):y1 + r_ + 1, a + 2:b - 1]
            else:
                banda = None
            if banda is not None and not banda.any():
                return False
        if x1 == x2:
            return not cajas[min(y1, y2):max(y1, y2) + 1, x1].any()
        if y1 == y2:
            return not cajas[y1, min(x1, x2):max(x1, x2) + 1].any()
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, p1, p2, 1, 1)
        return not (m & cajas).any()

    def grosor_perp(s: Segmento) -> float:
        c = int(round(s.c)); r = int(round(7 * esc))
        if s.eje == 0:
            sub = tinta[s.a0:s.a1 + 1, max(0, c - r):c + r + 1]
            cuenta = sub.sum(axis=1)
        else:
            sub = tinta[max(0, c - r):c + r + 1, s.a0:s.a1 + 1]
            cuenta = sub.sum(axis=0)
        cuenta = cuenta[cuenta > 0]
        if not len(cuenta):
            return 0.0
        # en verticales se toleran pines en los extremos; en horizontales no
        return float(np.percentile(cuenta, 50 if s.eje == 0 else 75))

    # orígenes: extremos del esqueleto que terminan un tramo recto (no flechas ni letras)
    ext_min_origen = max(8 * esc, 9.0)
    skc = sk0
    nbc = _vecinos(skc) * skc
    origenes = []
    for y, x in np.argwhere(nbc == 1):
        cid = int(lab[y, x])
        if not cid:
            continue
        for eje in (0, 1):
            c = x if eje == 0 else y
            a = y if eje == 0 else x
            atras_pos = extension(cid, a, 1, eje, c)    # hacia + (abajo/derecha)
            atras_neg = extension(cid, a, -1, eje, c)   # hacia - (arriba/izquierda)
            # en horizontal se exige un tramo largo: los cables horizontales casi nunca
            # llevan rótulos encima, y así no se unen símbolos de conector vecinos
            minimo = ext_min_origen if eje == 0 else max(20 * esc, 20.0)
            if atras_pos >= minimo and atras_neg <= 2 * esc:
                origenes.append((eje, c, a - atras_neg, -1, cid))
            elif atras_neg >= minimo and atras_pos <= 2 * esc:
                origenes.append((eje, c, a + atras_pos, 1, cid))

    def grosor_extremo(eje, c, a, sentido):
        r = int(round(7 * esc)); L = int(round(12 * esc))
        if eje == 0:
            lo, hi = sorted((a, a - sentido * L))
            sub = tinta[max(0, lo):hi + 1, max(0, c - r):c + r + 1]; cuenta = sub.sum(axis=1)
        else:
            lo, hi = sorted((a, a - sentido * L))
            sub = tinta[max(0, c - r):c + r + 1, max(0, lo):hi + 1]; cuenta = sub.sum(axis=0)
        cuenta = cuenta[cuenta > 0]
        return float(np.median(cuenta)) if len(cuenta) else 0.0

    vistos = set()
    for eje, c, inicio, sentido, comp in origenes:
        if (eje, c, inicio, sentido) in vistos:
            continue
        vistos.add((eje, c, inicio, sentido))
        if eje == 1 and grosor_extremo(eje, c, inicio, sentido) > 2.2 * grosor:
            continue                               # fila de pines, no cable
        objetivo = None
        lim = H if eje == 0 else W
        for k in range(1, gap_max + 1):
            a = inicio + sentido * k
            if not (0 <= a < lim):
                break
            found = None
            for d in (0, 1, -1, 2, -2):
                yy, xx = (a, c + d) if eje == 0 else (c + d, a)
                if 0 <= yy < H and 0 <= xx < W:
                    if cajas[yy, xx]:
                        found = "caja"; break
                    cid = lab[yy, xx]
                    if cid and cid != comp and ((eje == 0 and toca_caja[cid]) or extension(cid, a, sentido, eje, c) >= ext_min):
                        found = (int(cid), a); break
            if found == "caja":
                break
            if found:
                objetivo = found
                break
        if objetivo is None:
            continue
        cid, a = objetivo
        if eje == 1:
            # el destino tampoco puede ser una fila de pines
            if grosor_extremo(eje, c, a + sentido * int(12 * esc), sentido) > 2.2 * grosor:
                continue
        p1 = (c, inicio) if eje == 0 else (inicio, c)
        p2 = (c, a) if eje == 0 else (a, c)
        if libre(p1, p2):
            puentes.append((p1, p2))

    # puentes entre tramos largos colineales (método complementario)
    for segs, eje in ((V, 0), (Hs, 1)):
        segs_o = sorted(segs, key=lambda q: (round(q.c), q.a0))
        for s_ in segs_o:
            mejor = None
            for t_ in segs_o:
                if t_ is s_ or t_.comp == s_.comp or abs(t_.c - s_.c) > 3:
                    continue
                g = t_.a0 - s_.a1
                if 1 <= g <= gap_max and (mejor is None or g < mejor[0]):
                    mejor = (g, t_)
            if not mejor:
                continue
            t_ = mejor[1]
            if eje == 1 and min(s_.a1 - s_.a0, t_.a1 - t_.a0) < max(20 * esc, 20.0):
                continue
            c = int(round((s_.c + t_.c) / 2))
            if eje == 1 and (grosor_extremo(1, c, s_.a1, 1) > 2.2 * grosor or
                             grosor_extremo(1, c, t_.a0, -1) > 2.2 * grosor):
                continue
            p1 = (c, s_.a1) if eje == 0 else (s_.a1, c)
            p2 = (c, t_.a0) if eje == 0 else (t_.a0, c)
            if libre(p1, p2):
                puentes.append((p1, p2))

    cables_b = cables.copy()
    for p1, p2 in puentes:
        cv2.line(cables_b, p1, p2, 1, max(1, int(round(grosor * 0.8))))

    # --- cruces sin punto de unión: los cables se cruzan pero NO se conectan
    gk = max(3, int(round(grosor * 1.7)))
    puntos = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk)))
    Vb = _tramos(cables_b, 0, minlen)
    Hb_ = _tramos(cables_b, 1, minlen)
    def _run(v, centro):
        """Longitud del tramo de tinta que contiene 'centro' en el vector v."""
        if not (0 <= centro < len(v)) or not v[centro]:
            return 0
        a = centro
        while a > 0 and v[a - 1]:
            a -= 1
        b = centro
        while b < len(v) - 1 and v[b + 1]:
            b += 1
        return b - a + 1

    def hay_punto(x, y):
        """¿Hay un punto de empalme en el cruce (x, y)? Se compara con el grosor local de los cables."""
        d = int(round(8 * esc)) + 4
        tv = max(_run(tinta[y - d, :], x) if y - d >= 0 else 0, _run(tinta[min(H - 1, y + d), :], x))
        th = max(_run(tinta[:, x - d], y) if x - d >= 0 else 0, _run(tinta[:, min(W - 1, x + d)], y))
        tv = tv if tv <= 4 * grosor + 6 else 0     # una medida enorme es otra línea, no el grosor
        th = th if th <= 4 * grosor + 6 else 0
        k = int(min(max(tv, th, 2), 4 * grosor + 6)) + 2
        r = k + 3
        sub = tinta[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        ab = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        cy, cx = min(r, y), min(r, x)
        return bool(ab[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].any())

    cables_c = cables_b.copy()
    # un cruce de verdad sigue claramente a ambos lados (si no, es una T o un punto de unión)
    margen = max(int(round(3 * esc)), minlen)
    semi = int(round(grosor + 3 * esc))
    pares = []          # (punto_a, punto_b) que pertenecen a la misma red
    huecos = []         # tramos horizontales a redibujar (para el dibujo final)
    for v in Vb:
        x = int(round(v.c))
        for h in Hb_:
            y = int(round(h.c))
            if not (v.a0 + margen < y < v.a1 - margen and h.a0 + margen < x < h.a1 - margen):
                continue
            if hay_punto(x, y):
                continue                    # hay punto de unión: conectados
            # cortar el horizontal y rehacer el vertical
            cables_c[max(0, y - semi):y + semi + 1, max(0, x - semi):x + semi + 1] = 0
            cv2.line(cables_c, (x, max(0, y - semi - 1)), (x, y + semi + 1), 1, max(1, int(round(grosor * 0.8))))
            pa, pb = (x - semi - 2, y), (x + semi + 2, y)
            pares.append((pa, pb))
            huecos.append((pa, pb))

    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(cables_c, 8)
    padre = list(range(n2))

    def raiz(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    def comp_en(p):
        x, y = p
        for d in range(0, 4):
            for yy in (y - d, y + d):
                for xx in (x - d, x + d, x):
                    if 0 <= yy < H and 0 <= xx < W and lab2[yy, xx]:
                        return int(lab2[yy, xx])
        return 0

    for pa, pb in pares:
        a, b = comp_en(pa), comp_en(pb)
        if a and b:
            padre[raiz(a)] = raiz(b)

    grupos = {}
    for i in range(1, n2):
        grupos.setdefault(raiz(i), []).append(i)

    # --- construir redes
    tr = Trazado(ancho=W, alto=H, escala_trazo=grosor)
    sk_all = _podar(_esqueleto(cables_c), int(10 * esc))
    mapa = np.zeros((H, W), np.int32)
    comp_a_red = {}

    def bbox(miembros):
        x0 = min(st2[m, 0] for m in miembros); y0 = min(st2[m, 1] for m in miembros)
        x1 = max(st2[m, 0] + st2[m, 2] for m in miembros); y1 = max(st2[m, 1] + st2[m, 3] for m in miembros)
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

    orden = sorted(grupos.values(), key=lambda g: (bbox(g)[1] // 40, bbox(g)[0]))
    nid = 0
    for miembros in orden:
        x, y, w, h = bbox(miembros)
        area = sum(int(st2[m, 4]) for m in miembros)
        if max(w, h) < 18 * esc or area < 20 * esc:
            continue
        sub = np.isin(lab2[y:y + h, x:x + w], miembros)
        sk = (sk_all[y:y + h, x:x + w] * sub).astype(np.uint8)
        pls = _polilineas(sk)
        pls = [[(px + x, py + y) for px, py in p] for p in pls]
        for pa, pb in huecos:
            if comp_en(pa) in miembros:
                pls.append([pa, pb])
        lon = sum(np.hypot(p[j + 1][0] - p[j][0], p[j + 1][1] - p[j][1]) for p in pls for j in range(len(p) - 1))
        if lon < 18 * esc:
            continue
        nid += 1
        for m in miembros:
            comp_a_red[m] = nid
        mapa[y:y + h, x:x + w][sub] = nid
        # color: solo en el eje de los tramos finos (no pines ni letras)
        fino = (sk > 0) & (tinta[y:y + h, x:x + w] > 0) & (dt[y:y + h, x:x + w] <= grosor * 0.75)
        px = img[y:y + h, x:x + w][fino]
        cols = []
        if len(px):
            q = (px // 32).astype(np.int32)
            claves, cuentas = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_counts=True)
            for k_ in np.argsort(-cuentas)[:3]:
                if cuentas[k_] < 0.12 * len(px):
                    continue
                cc = claves[k_]
                rgb = ((cc // 64) * 32 + 16, ((cc // 8) % 8) * 32 + 16, (cc % 8) * 32 + 16)
                nombre = _nombre_color(rgb)
                if nombre not in cols:
                    cols.append(nombre)
        nb = _vecinos(sk) * sk
        ext = [(int(px_ + x), int(py_ + y)) for py_, px_ in np.argwhere(nb == 1)]
        def _l(p):
            return sum(np.hypot(p[j + 1][0] - p[j][0], p[j + 1][1] - p[j][1]) for j in range(len(p) - 1))
        mejor = max(pls, key=_l)
        segs = [(mejor[j], mejor[j + 1]) for j in range(len(mejor) - 1)]
        a, b = max(segs, key=lambda ab: np.hypot(ab[1][0] - ab[0][0], ab[1][1] - ab[0][1]))
        ancla = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        tr.redes[nid] = Red(nid, (x, y, w, h), pls, float(lon), cols, ext[:12], ancla, miembros[0])

    tr.etiquetas = mapa
    nc, labc, stc, _ = cv2.connectedComponentsWithStats(cajas, 8)
    tr.cajas_lab = labc
    tr.cajas_rect = {i: tuple(int(v) for v in stc[i, :4]) for i in range(1, nc)}

    # --- raíles: tramos horizontales muy largos
    for s in sorted(_tramos(cables_c, 1, int(W * 0.45)), key=lambda s: s.c):
        if s.a1 - s.a0 < 0.5 * W:
            continue
        y = int(round(s.c)); x = (s.a0 + s.a1) // 2
        rid = int(mapa[y, x])
        if rid and all(r.red_id != rid for r in tr.railes):
            tr.railes.append(Rail(rid, s.c, s.a0, s.a1))

    # --- puntos donde cada cable baja/sube al raíl (p. ej. puntos de masa)
    for ri, r in enumerate(tr.railes):
        y = int(round(r.y))
        d = int(round(grosor + 4 * esc))
        for sentido in (-1, 1):
            yy = y + sentido * d
            if not (0 <= yy < H):
                continue
            fila = (mapa[yy] == r.red_id).astype(np.int8)
            dd = np.diff(np.concatenate([[0], fila, [0]]))
            for x0, x1 in zip(np.nonzero(dd == 1)[0], np.nonzero(dd == -1)[0]):
                x = int((x0 + x1 - 1) // 2)
                if not (0.03 * W < x < 0.97 * W):
                    continue
                # el cable debe alejarse del raíl al menos minlen
                k = 0
                while k < minlen + 2 and 0 <= y + sentido * (d + k) < H and \
                        (mapa[y + sentido * (d + k), max(0, x - 2):x + 3] == r.red_id).any():
                    k += 1
                if k >= minlen:
                    tr.uniones_rail.append((ri, r.red_id, x, y))
    tr.uniones_rail.sort()
    limpias = []
    for u in tr.uniones_rail:
        if limpias and limpias[-1][0] == u[0] and abs(limpias[-1][2] - u[2]) <= 6 * esc:
            continue
        limpias.append(u)
    tr.uniones_rail = limpias
    return tr
