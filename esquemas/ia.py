"""Clasificación de redes con la API de Claude (visión + salida estructurada).

Claude recibe:
  1. el esquema original,
  2. el mismo esquema con cada red (cable o grupo de cables unidos) coloreada
     y numerada por el trazado automático,
  3. una lista con las redes, los raíles detectados y el texto del PDF.

Devuelve, mediante una herramienta con esquema JSON, qué redes son positivos
y cuáles masas, dónde están los fusibles y los puntos de masa, y una breve
explicación en español.
"""
from __future__ import annotations

import base64
import json
import math

import cv2
import numpy as np

from .trazado import Trazado

MODELOS = {
    "Claude Opus 5.5 (más preciso)": "claude-opus-5-5",
    "Claude Sonnet 5.5 (equilibrado)": "claude-sonnet-5-5",
    "Claude Haiku 5.5 (más barato)": "claude-haiku-5-5",
}
MODELO_POR_DEFECTO = "claude-opus-5-5"

# límites de imagen de la API (nivel de alta resolución de los modelos 5.x)
LADO_MAX = 2400
TOKENS_MAX = 4600

_PALETA = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 190, 190), (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40),
    (128, 0, 0), (0, 128, 128), (255, 140, 180), (100, 100, 255), (0, 160, 0),
]

HERRAMIENTA = {
    "name": "registrar_analisis",
    "description": "Registra la clasificación de positivos y masas del esquema eléctrico.",
    "input_schema": {
        "type": "object",
        "properties": {
            "razonamiento": {
                "type": "string",
                "description": "Análisis previo breve: de dónde sale la alimentación, qué fusibles hay, "
                               "qué redes van a masa. Escríbelo antes de rellenar el resto.",
            },
            "es_esquema": {"type": "boolean", "description": "false si la imagen no es un esquema eléctrico"},
            "railes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "red_id": {"type": "integer"},
                        "borne": {"type": "string", "description": "30, 15, 31, 87, 75... o 'otro'"},
                    },
                    "required": ["red_id", "borne"],
                },
            },
            "positivos": {
                "type": "array",
                "description": "Redes que llevan tensión positiva de alimentación (no señales ni buses).",
                "items": {
                    "type": "object",
                    "properties": {
                        "red_id": {"type": "integer"},
                        "tipo": {
                            "type": "string",
                            "enum": ["+30 permanente", "+15 con contacto", "tras fusible",
                                     "alimentación conmutada"],
                        },
                        "origen": {"type": "string", "description": "Fusible, relé o raíl del que viene"},
                        "alimenta": {"type": "string", "description": "Componente(s) a los que llega"},
                    },
                    "required": ["red_id", "tipo"],
                },
            },
            "masas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "red_id": {"type": "integer"},
                        "punto_masa": {"type": "string", "description": "p. ej. G03"},
                        "componentes": {"type": "string", "description": "Componentes que toman masa por esta red"},
                    },
                    "required": ["red_id"],
                },
            },
            "fusibles": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "nombre": {"type": "string", "description": "p. ej. F11 40A (en P03)"},
                        "x": {"type": "number"}, "y": {"type": "number"},
                        "ancho": {"type": "number"}, "alto": {"type": "number"},
                        "alimenta": {"type": "string"},
                    },
                    "required": ["nombre", "x", "y"],
                },
            },
            "puntos_masa": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "nombre": {"type": "string"},
                        "x": {"type": "number"}, "y": {"type": "number"},
                        "ubicacion": {"type": "string", "description": "dónde está en el vehículo, si se sabe"},
                    },
                    "required": ["nombre", "x", "y"],
                },
            },
            "explicacion": {
                "type": "string",
                "description": "Explicación breve (4-8 frases) para un técnico: de dónde llega el positivo, "
                               "qué fusibles protegen qué, y por dónde toman masa los componentes.",
            },
            "avisos": {"type": "array", "items": {"type": "string"},
                       "description": "Dudas o zonas que conviene comprobar a mano."},
        },
        "required": ["razonamiento", "es_esquema", "positivos", "masas", "fusibles",
                     "puntos_masa", "explicacion"],
    },
}

SISTEMA = """Eres un técnico experto en electricidad del automóvil y en lectura de esquemas \
eléctricos (normas DIN 72552: 30 = positivo de batería permanente, 15 = positivo con contacto, \
31 = masa; esquemas tipo HGS, Autodata, ElsaPro, PSA, etc.).

Tu tarea es identificar en un esquema los POSITIVOS de alimentación y las MASAS:
- Positivo: raíl 30/15, cables desde batería, cables que salen de un fusible o de un relé de \
  alimentación hacia los consumidores. NO marques líneas de señal, sensores, buses CAN/LIN, \
  ni salidas de mando de centralitas a actuadores (salvo que sean claramente su alimentación).
- Masa: raíl 31, puntos de masa (G.., M.., símbolo ⏚) y cables que van a ellos. En muchos \
  fabricantes los cables de masa tienen códigos que empiezan por M (PSA) o son marrones (VAG).

Trabajas sobre redes numeradas por un trazado automático. Usa SOLO los números de red que \
aparecen en la imagen numerada. Si una red mezcla por error dos cables distintos, \
clasifícala por su función principal y añade un aviso. Las coordenadas que des (fusibles, \
puntos de masa) deben estar en píxeles de las imágenes que recibes. Responde siempre en español \
llamando a la herramienta registrar_analisis."""


def _escala(w: int, h: int) -> float:
    s = min(LADO_MAX / max(w, h), math.sqrt(TOKENS_MAX * 784 / (w * h)))
    return min(s, 2.0)


def imagen_numerada(img: np.ndarray, tr: Trazado, s: float) -> np.ndarray:
    """Esquema aclarado con cada red coloreada y su número."""
    base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    base = (base.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
    grosor = max(2, int(round(tr.escala_trazo * s * 0.9)))
    for rid, red in tr.redes.items():
        col = _PALETA[rid % len(_PALETA)]
        for p in red.polilineas:
            pts = (np.array(p, np.float32) * s).astype(np.int32)
            cv2.polylines(base, [pts], False, col, grosor, cv2.LINE_AA)
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    esc = max(0.38, 0.42 * s)
    for rid, red in tr.redes.items():
        col = _PALETA[rid % len(_PALETA)]
        x, y = int(red.ancla[0] * s) + 4, int(red.ancla[1] * s) - 3
        txt = str(rid)
        (tw, th), _ = cv2.getTextSize(txt, fuente, esc, 1)
        x = min(max(0, x), base.shape[1] - tw - 4)
        y = min(max(th + 3, y), base.shape[0] - 3)
        cv2.rectangle(base, (x - 2, y - th - 2), (x + tw + 2, y + 3), (255, 255, 255), -1)
        cv2.rectangle(base, (x - 2, y - th - 2), (x + tw + 2, y + 3), col, 1)
        cv2.putText(base, txt, (x, y), fuente, esc, (0, 0, 0), 1, cv2.LINE_AA)
    return base


def _png_b64(img_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return base64.standard_b64encode(buf.tobytes()).decode()


def _descripcion_redes(tr: Trazado, s: float, rotulos_rail: dict, nombres_union: dict) -> str:
    lineas = [f"Tamaño de las imágenes: {int(tr.ancho * s)} x {int(tr.alto * s)} px."]
    if tr.railes:
        lineas.append("Raíles horizontales largos detectados:")
        for i, r in enumerate(tr.railes):
            rot = rotulos_rail.get(i) or "sin rótulo leído"
            lineas.append(f"  - red {r.red_id}: y≈{r.y * s:.0f}, rótulo leído: {rot}")
    if tr.uniones_rail:
        lineas.append("Puntos donde un cable llega a un raíl (x, y):")
        for (ri, rid, x, y) in tr.uniones_rail:
            nombre = nombres_union.get((ri, x)) or "?"
            lineas.append(f"  - raíl de la red {rid}: ({x * s:.0f}, {y * s:.0f}) rótulo: {nombre}")
    lineas.append("Redes (id: colores del cable, caja x,y,ancho,alto, extremos):")
    for rid, red in tr.redes.items():
        x, y, w, h = red.mascara_bbox
        ext = ", ".join(f"({a * s:.0f},{b * s:.0f})" for a, b in red.extremos[:6])
        cols = "/".join(red.colores) or "?"
        lineas.append(f"  {rid}: {cols}; caja {x * s:.0f},{y * s:.0f},{w * s:.0f},{h * s:.0f}; extremos {ext}")
    return "\n".join(lineas)


def clasificar_con_claude(img: np.ndarray, tr: Trazado, texto_pdf: str, api_key: str,
                          modelo: str = MODELO_POR_DEFECTO, rotulos_rail=None, nombres_union=None,
                          max_tokens: int = 6000, cliente=None) -> dict:
    """Llama a la API y devuelve el resultado en coordenadas de la imagen original."""
    import anthropic

    rotulos_rail = rotulos_rail or {}
    nombres_union = nombres_union or {}
    s = _escala(tr.ancho, tr.alto)
    limpia = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    numerada = imagen_numerada(img, tr, s)

    texto = (
        "Imagen 1: esquema original. Imagen 2: el mismo esquema con las redes detectadas "
        "coloreadas y numeradas (ambas al mismo tamaño y escala).\n\n"
        + _descripcion_redes(tr, s, rotulos_rail, nombres_union)
        + "\n\nTexto extraído del PDF (leyendas, listas de componentes):\n"
        + (texto_pdf or "(sin texto)")
        + "\n\nClasifica las redes: positivos (con su tipo y de qué fusible o raíl vienen) y masas. "
          "Indica también la posición (centro y tamaño aproximado) de cada fusible que alimente algo "
          "de este esquema y de cada punto de masa, y escribe la explicación."
    )

    cliente = cliente or anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=180)
    resp = cliente.messages.create(
        model=modelo,
        max_tokens=max_tokens,
        system=SISTEMA,
        tools=[HERRAMIENTA],
        tool_choice={"type": "tool", "name": "registrar_analisis"},
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(limpia)}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(numerada)}},
                {"type": "text", "text": texto},
            ],
        }],
    )
    datos = None
    for bloque in resp.content:
        if getattr(bloque, "type", "") == "tool_use":
            datos = dict(bloque.input)
            break
    if datos is None:
        raise RuntimeError("Claude no devolvió el análisis estructurado.")
    datos["_uso"] = {"entrada": resp.usage.input_tokens, "salida": resp.usage.output_tokens, "modelo": modelo}
    return desescalar(datos, s)


def desescalar(datos: dict, s: float) -> dict:
    """Pasa las coordenadas de la imagen enviada a la imagen original."""
    for clave in ("fusibles", "puntos_masa"):
        for el in datos.get(clave, []) or []:
            for k in ("x", "y", "ancho", "alto"):
                if isinstance(el.get(k), (int, float)):
                    el[k] = el[k] / s
    return datos


def guardar_material_depuracion(img, tr, ruta_prefijo: str):
    """Guarda las imágenes que se enviarían a Claude (útil para revisar)."""
    s = _escala(tr.ancho, tr.alto)
    cv2.imwrite(ruta_prefijo + "_numerada.png", cv2.cvtColor(imagen_numerada(img, tr, s), cv2.COLOR_RGB2BGR))
    return s


def a_json(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, indent=2)
