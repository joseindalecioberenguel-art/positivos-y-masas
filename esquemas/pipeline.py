"""Flujo completo: PDF de entrada -> PDF con positivos y masas marcados + informe."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Callable

import pymupdf

from . import textos
from .ia import MODELO_POR_DEFECTO, _escala, clasificar_con_claude, desescalar
from .pdf_io import fuentes_del_documento, texto_del_documento
from .salida import dibujar_en_pagina, pagina_informe
from .reglas import Interprete
from .trazado import Trazado, analizar_imagen

BORNES_POSITIVOS = {"30", "15", "75", "87", "50"}
BORNES_MASA = {"31"}


@dataclass
class ResultadoImagen:
    clave: str
    paginas: list
    trazado: Trazado
    resultado: dict
    es_esquema: bool = True


@dataclass
class Resultado:
    pdf: bytes
    imagenes: list = field(default_factory=list)   # ResultadoImagen
    avisos: list = field(default_factory=list)
    uso: list = field(default_factory=list)
    cupo_agotado: bool = False          # todas las cuentas de IA sin consultas
    ia_usada: list = field(default_factory=list)


def abrir_documento(datos: bytes) -> pymupdf.Document:
    """Abre un PDF o una imagen (JPG, PNG, captura de pantalla...) como documento PDF."""
    if datos[:5] == b"%PDF-":
        return pymupdf.open(stream=datos, filetype="pdf")
    img = pymupdf.open(stream=datos)          # PyMuPDF detecta el formato de imagen
    pdf = img.convert_to_pdf()
    return pymupdf.open(stream=pdf, filetype="pdf")


def _parece_esquema_vectorial(page: pymupdf.Page) -> bool:
    """Filtro rápido para no analizar páginas de texto o portadas."""
    if len(page.get_drawings()) < 60:
        return False
    palabras = {w[4] for w in page.get_text("words")}
    return not palabras or bool(palabras & {"30", "31", "15", "31.", "30.", "Kl.30", "Kl.31"})


def _fusionar(tr: Trazado, ia: dict, rot: dict, nombres: dict) -> dict:
    """Combina lo que dice Claude con lo detectado de forma segura (raíles)."""
    validos = set(tr.redes)
    res = dict(ia)
    res["positivos"] = [p for p in ia.get("positivos", []) if p.get("red_id") in validos]
    res["masas"] = [p for p in ia.get("masas", []) if p.get("red_id") in validos]
    pos = {p["red_id"] for p in res["positivos"]}
    mas = {p["red_id"] for p in res["masas"]}
    avisos = list(ia.get("avisos", []) or [])
    # si Claude no ha dado bornes de raíl, usar la lectura automática
    borne = {r.get("red_id"): str(r.get("borne", "")) for r in ia.get("railes", []) or []}
    for i, r in enumerate(tr.railes):
        borne.setdefault(r.red_id, rot.get(i, ""))
        b = borne.get(r.red_id, "")
        if b in BORNES_MASA and r.red_id not in mas:
            res["masas"].append({"red_id": r.red_id, "punto_masa": "Raíl 31", "componentes": ""})
            mas.add(r.red_id)
        if b in BORNES_POSITIVOS and r.red_id not in pos:
            res["positivos"].append({"red_id": r.red_id, "tipo": "+30 permanente" if b == "30" else f"+{b}",
                                     "origen": f"Raíl {b}", "alimenta": ""})
            pos.add(r.red_id)
    conflicto = pos & mas
    if conflicto:
        avisos.append(f"Redes marcadas a la vez como positivo y masa (se dejan como masa): {sorted(conflicto)}")
        res["positivos"] = [p for p in res["positivos"] if p["red_id"] not in conflicto]
    # puntos de masa: si Claude no los da, usar las uniones con el raíl 31
    if not res.get("puntos_masa"):
        res["puntos_masa"] = []
        for (ri, rid, x, y) in tr.uniones_rail:
            if borne.get(rid) in BORNES_MASA:
                res["puntos_masa"].append({"nombre": nombres.get((ri, x)) or "", "x": x, "y": y})
    else:
        # ajustar cada punto al cruce real con el raíl más cercano (más preciso que la IA)
        for pm in res["puntos_masa"]:
            cand = [(abs(x - pm["x"]) + abs(y - pm["y"]), x, y) for (ri, rid, x, y) in tr.uniones_rail]
            if cand:
                dmin, x, y = min(cand)
                if dmin < 40 * max(1.0, tr.escala_trazo / 3.8):
                    pm["x"], pm["y"] = x, y
    res["avisos"] = avisos
    res["_borne_rail"] = borne
    return res


def analizar_pdf(datos_pdf: bytes, paginas: list | None = None, usar_ia: bool = False,
                 api_key: str | None = None, modelo: str = MODELO_POR_DEFECTO,
                 progreso: Callable[[float, str], None] | None = None,
                 respuesta_simulada: dict | None = None,
                 ia_libre: list | None = None) -> Resultado:
    """Analiza el PDF y devuelve el PDF anotado.

    paginas: índices (0-based) a analizar; None = detectar automáticamente.
    ia_libre: cuentas de IA compatibles con OpenAI para revisar el resultado, en orden de
        preferencia: [{"nombre", "clave", "base", "modelo", "imagen"}]. Si una agota su
        cupo se prueba la siguiente; si fallan todas se queda el resultado automático.
    respuesta_simulada: para pruebas, usa este dict en lugar de llamar a la API.
    """
    def avisar(f, txt):
        if progreso:
            progreso(f, txt)

    doc = abrir_documento(datos_pdf)
    auto = paginas is None
    fuentes = fuentes_del_documento(doc, range(len(doc)) if auto else paginas)
    texto = texto_del_documento(doc)
    salida = Resultado(pdf=b"")

    # agrupar páginas que muestran la misma imagen (se analiza una vez)
    grupos: dict[str, list] = {}
    for f in fuentes:
        grupos.setdefault(f.clave, []).append(f)

    total = len(grupos)
    for n, (clave, fs) in enumerate(grupos.items()):
        principal = max(fs, key=lambda f: f.fraccion_visible)
        if auto and principal.modo == "render" and not _parece_esquema_vectorial(doc[principal.pagina]):
            continue
        avisar(n / max(1, total), f"Trazando cables (página {principal.pagina + 1})…")
        tr = analizar_imagen(principal.imagen)
        page = doc[principal.pagina]
        avisar((n + 0.2) / max(1, total), f"Leyendo rótulos (página {principal.pagina + 1})…")
        tokens = textos.leer(principal.imagen, page, principal.matriz, principal.modo)
        interp = Interprete(tr, tokens, texto)
        bornes = interp.bornes_railes()
        rot = {i: bornes.get(r.red_id, "") for i, r in enumerate(tr.railes)}
        nombres = {(ri, x): interp.nombre_union(x, y) for (ri, rid, x, y) in tr.uniones_rail}

        auto_res = interp.interpretar()
        hay_algo = bool(auto_res["positivos"] or auto_res["masas"])
        candidata = hay_algo or (principal.modo == "raster" and len(tr.redes) >= 8)
        if auto and not candidata:
            continue

        if usar_ia:
            avisar((n + 0.4) / max(1, total), f"Consultando a Claude (página {principal.pagina + 1})…")
            if respuesta_simulada is not None:
                import copy
                ia = desescalar(copy.deepcopy(respuesta_simulada), _escala(tr.ancho, tr.alto))
            else:
                ia = clasificar_con_claude(principal.imagen, tr, texto, api_key, modelo, rot, nombres)
            if ia.get("_uso"):
                salida.uso.append(ia["_uso"])
            if ia.get("es_esquema") is False and auto:
                continue
            res = _fusionar(tr, ia, rot, nombres)
        else:
            if not hay_algo:
                continue
            res = auto_res
            cuentas = [c for c in (ia_libre or []) if c.get("clave")]
            if cuentas and not salida.cupo_agotado:
                from . import ia_libre as il
                for c in cuentas:
                    avisar((n + 0.5) / max(1, total), f"Revisando con IA ({c['nombre']})…")
                    try:
                        res = il.revisar(principal.imagen, tr, interp, auto_res, c["clave"], c["base"],
                                         c["modelo"], c.get("imagen", True))
                        salida.ia_usada.append(f"{c['nombre']} · {res.get('_ia', '')}")
                        break
                    except il.CupoAgotado:
                        salida.avisos.append(f"{c['nombre']}: se han agotado las consultas gratuitas de hoy.")
                        continue
                    except il.ClaveNoValida:
                        salida.avisos.append(f"{c['nombre']}: la clave no es válida o ha caducado.")
                        continue
                    except Exception as e:  # la IA falló: se queda el automático
                        salida.avisos.append(f"{c['nombre']}: la IA no respondió bien ({str(e)[:120]}). "
                                             "Se muestra el resultado automático.")
                        break
                else:
                    salida.cupo_agotado = True

        avisar((n + 0.8) / max(1, total), "Dibujando sobre el PDF…")
        for f in fs:
            dibujar_en_pagina(doc[f.pagina], f, tr, res, leyenda=True)
        salida.imagenes.append(ResultadoImagen(clave, [f.pagina for f in fs], tr, res))

    if not salida.imagenes:
        salida.avisos.append("No se ha encontrado ningún esquema analizable en las páginas indicadas.")
    titulo = (doc.metadata or {}).get("title") or "Esquema eléctrico"
    for ri in salida.imagenes:
        con_ia = usar_ia or bool(ri.resultado.get("_ia"))
        pagina_informe(doc, titulo, ri.paginas, ri.resultado, con_ia,
                       ri.resultado.get("_ia") or (ri.resultado.get("_uso") or {}).get("modelo", modelo))
    buf = io.BytesIO()
    doc.save(buf, garbage=3, deflate=True)
    salida.pdf = buf.getvalue()
    avisar(1.0, "Listo")
    return salida
