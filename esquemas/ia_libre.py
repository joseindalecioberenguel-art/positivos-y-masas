"""Revisión con IA mediante APIs compatibles con OpenAI (OpenRouter, DeepSeek, Mistral...).

La IA no parte de cero: recibe lo que ya ha encontrado el análisis automático
(redes de cables, rótulos cercanos, componentes que toca cada red, fusibles,
leyenda) y, si el modelo acepta imágenes, el esquema con las redes numeradas.
Su trabajo es corregir y completar la clasificación y redactar la explicación.
Si la IA falla o se agota el cupo, se mantiene el resultado automático.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request

import cv2
import numpy as np

from .trazado import Trazado

URL_APP = "https://positivos-y-masas.streamlit.app"

# Modelos gratuitos de OpenRouter que responden bien en JSON y aceptan imagen (dic. 2026).
# Si alguno deja de existir, OpenRouter pasa al siguiente; el último recurso es el router.
MODELOS_GRATIS = ["google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free",
                  "meta/muse-ember-1.1:free"]
# Tiempo máximo de cada intento y de toda la revisión: si la IA tarda más,
# se queda el resultado automático (el usuario no espera eternamente).
T_INTENTO = 110
T_TOTAL = 200

PROVEEDORES = {
    "OpenRouter (modelos gratis)": {"base": "https://openrouter.ai/api/v1", "modelo": "openrouter/free", "imagen": True},
    "DeepSeek": {"base": "https://api.deepseek.com", "modelo": "deepseek-v4-flash", "imagen": False},
    "Mistral": {"base": "https://api.mistral.ai/v1", "modelo": "mistral-small-latest", "imagen": False},
}


class CupoAgotado(Exception):
    """La cuenta ha agotado sus consultas gratuitas (o su saldo)."""


class ClaveNoValida(Exception):
    pass


class ErrorIA(Exception):
    pass


SISTEMA = """Eres un técnico experto en electricidad del automóvil. Revisas el análisis automático de un \
esquema eléctrico para marcar POSITIVOS (alimentación: borne 30/15, salidas de fusibles y relés de \
alimentación) y MASAS (borne 31, puntos de masa, cables de masa). No marques señales, sensores ni buses \
CAN/LIN. Usa solo los números de red que te dan. No escribas tu razonamiento: responde directamente \
y SOLO con un objeto JSON válido, en español, empezando por "{"."""

FORMATO = """Devuelve exactamente este JSON:
{
  "positivos": [{"red_id": 12, "tipo": "+30 permanente | +15 con contacto | tras fusible | alimentación conmutada",
                 "origen": "fusible, relé o borne del que viene", "alimenta": "componentes"}],
  "masas": [{"red_id": 4, "punto_masa": "G03...", "componentes": "componentes que toman masa"}],
  "quitar": [ids de redes que el análisis automático marcó mal],
  "explicacion": "4-8 frases para un técnico: de dónde llega el positivo, qué alimenta cada fusible y dónde toma masa cada componente. Nombra componentes, fusibles y puntos de masa, NUNCA números de red (el lector no los ve)",
  "avisos": ["dudas o zonas a comprobar, citando componentes y no números de red"]
}
Incluye en "positivos" y "masas" TODAS las redes que lo sean (también las que ya estaban bien)."""


def _png_data_url(img_rgb: np.ndarray, lado: int = 1600) -> str:
    h, w = img_rgb.shape[:2]
    s = min(1.0, lado / max(h, w))
    if s < 1:
        img_rgb = cv2.resize(img_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def describir(interp, tr: Trazado, res_auto: dict, max_redes: int = 90) -> str:
    """Resumen en texto de todo lo que ha detectado el análisis automático."""
    # rótulos cercanos a cada red
    rotulos = {}
    for t in interp.tokens_dibujo:
        h = max(4.0, t.y1 - t.y0)
        rid, _ = interp.red_cercana(t.cx, t.cy, 2.5 * h)
        if rid:
            rotulos.setdefault(rid, []).append(t.texto)
    lineas = []
    if tr.railes:
        b = res_auto.get("_borne_rail", {})
        lineas.append("Raíles horizontales: " + "; ".join(
            f"red {r.red_id} (borne leído: {b.get(r.red_id) or '?'})" for r in tr.railes))
    lineas.append("\nRedes de cables (id: colores; componentes que toca; rótulos junto al cable):")
    redes = sorted(tr.redes.values(), key=lambda r: -r.longitud)[:max_redes]
    for red in sorted(redes, key=lambda r: r.id):
        comps = [interp.caja_nombre.get(c, "?") for c in interp.componentes_de_red(red.id)]
        rot = ", ".join(dict.fromkeys(rotulos.get(red.id, [])))[:120]
        lineas.append(f"  {red.id}: {'/'.join(red.colores) or '?'}; toca: {', '.join(comps) or '-'}; "
                      f"rótulos: {rot or '-'}")
    lineas.append("\nFusibles leídos: " + ("; ".join(
        f"{f['nombre']} -> {f.get('alimenta') or '?'}" for f in res_auto.get("fusibles", [])) or "ninguno"))
    lineas.append("Puntos de masa: " + ("; ".join(
        f"{p.get('nombre') or '?'} ({p.get('ubicacion') or ''})" for p in res_auto.get("puntos_masa", [])) or "ninguno"))
    lineas.append("\nResultado automático actual:")
    for p in res_auto.get("positivos", []):
        lineas.append(f"  POSITIVO red {p['red_id']}: {p.get('tipo')} desde {p.get('origen')} -> {p.get('alimenta')}")
    for m in res_auto.get("masas", []):
        lineas.append(f"  MASA red {m['red_id']}: {m.get('punto_masa')} ({m.get('componentes')})")
    if interp.desc:
        ley = "; ".join(f"{k}: {v}" for k, v in list(interp.desc.items())[:80])
        lineas.append("\nLeyenda de componentes: " + ley[:3500])
    return "\n".join(lineas)


def _llamar_sin_limite(base: str, clave: str, modelo: str, mensajes: list, timeout: int = 100,
                      formato_json: bool = True, razonamiento: dict | None = None) -> tuple:
    cuerpo = {"model": modelo, "messages": mensajes, "temperature": 0.1, "max_tokens": 16000}
    if isinstance(modelo, (list, tuple)):     # lista: OpenRouter prueba uno tras otro
        cuerpo["model"], cuerpo["models"] = modelo[0], list(modelo)
    if formato_json:
        cuerpo["response_format"] = {"type": "json_object"}
    if "openrouter.ai" in base:
        # los modelos gratuitos suelen "pensar en voz alta" y se quedan sin espacio para
        # el resultado: se les pide razonar poco
        # (los modelos que "piensan" necesitan margen: por eso max_tokens es alto)
        cuerpo["reasoning"] = razonamiento or {"effort": "low"}
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", data=json.dumps(cuerpo).encode(), method="POST",
        headers={"Authorization": f"Bearer {clave}", "Content-Type": "application/json",
                 "HTTP-Referer": URL_APP, "X-Title": "Positivos y masas"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            datos = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detalle = e.read().decode("utf-8", "replace")[:300]
        diario = any(t in detalle.lower() for t in ("per-day", "per day", "daily", "credits", "quota"))
        if e.code == 402 or (e.code == 429 and diario):
            raise CupoAgotado(detalle) from e
        if e.code == 429:   # un modelo saturado en ese momento: se prueba con el siguiente
            raise ErrorIA("modelo saturado: " + detalle[:120]) from e
        if e.code in (401, 403):
            raise ClaveNoValida(detalle) from e
        raise ErrorIA(f"HTTP {e.code}: {detalle}") from e
    except Exception as e:  # red caída, tiempo agotado...
        raise ErrorIA(str(e)) from e
    if "error" in datos:
        msg = str(datos["error"])
        if "rate" in msg.lower() or "429" in msg or "quota" in msg.lower():
            raise CupoAgotado(msg)
        raise ErrorIA(msg)
    try:
        msg = datos["choices"][0]["message"]
    except Exception as e:
        raise ErrorIA("Respuesta inesperada de la IA") from e
    contenido = msg.get("content") or ""
    if isinstance(contenido, list):          # algunos proveedores devuelven partes
        contenido = "".join(p.get("text", "") for p in contenido if isinstance(p, dict))
    if "{" not in contenido:                 # modelos que "piensan": el JSON puede ir aquí
        contenido = (contenido + "\n" + str(msg.get("reasoning") or "")).strip()
    return contenido, datos.get("model", str(modelo))


def _llamar(base, clave, modelo, mensajes, timeout: int = T_INTENTO, formato_json: bool = True,
            razonamiento: dict | None = None):
    """Igual que _llamar_sin_limite pero corta a los `timeout` segundos de reloj
    (urllib solo limita cada lectura y un modelo lento puede tardar minutos)."""
    import threading
    caja = {}

    def tarea():
        try:
            caja["ok"] = _llamar_sin_limite(base, clave, modelo, mensajes, timeout=timeout,
                                            formato_json=formato_json, razonamiento=razonamiento)
        except BaseException as e:  # noqa: BLE001
            caja["error"] = e

    h = threading.Thread(target=tarea, daemon=True)
    h.start()
    h.join(timeout)
    if h.is_alive():
        raise ErrorIA(f"la IA tardó más de {timeout} s")
    if "error" in caja:
        raise caja["error"]
    return caja["ok"]


def _extraer_json(texto: str) -> dict:
    """Busca el objeto JSON de la respuesta aunque venga con texto alrededor."""
    texto = re.sub(r"```(?:json)?", "", texto or "")
    candidatos = []
    pila = 0
    inicio = None
    for k, ch in enumerate(texto):
        if ch == "{":
            if pila == 0:
                inicio = k
            pila += 1
        elif ch == "}" and pila:
            pila -= 1
            if pila == 0 and inicio is not None:
                candidatos.append(texto[inicio:k + 1])
    for c in sorted(candidatos, key=len, reverse=True):
        try:
            d = json.loads(c)
        except Exception:
            try:
                d = json.loads(re.sub(r",\s*([}\]])", r"\1", c))   # comas sobrantes
            except Exception:
                continue
        if isinstance(d, dict) and ("positivos" in d or "masas" in d or "explicacion" in d):
            return d
    raise ErrorIA("respuesta sin JSON: " + re.sub(r"\s+", " ", texto)[:140])


def revisar(img: np.ndarray, tr: Trazado, interp, res_auto: dict, clave: str,
            base: str = PROVEEDORES["OpenRouter (modelos gratis)"]["base"],
            modelo: str = "openrouter/free", con_imagen: bool = True) -> dict:
    """Devuelve el resultado revisado por la IA (fusionado con el automático)."""
    from .ia import imagen_numerada   # numera las redes sobre el esquema

    texto = ("Esquema eléctrico ya analizado de forma automática. Revisa y corrige.\n\n"
             + describir(interp, tr, res_auto) + "\n\n" + FORMATO)
    contenido = [{"type": "text", "text": texto}]
    if con_imagen:
        s = min(1.0, 1600 / max(tr.ancho, tr.alto))
        contenido.append({"type": "image_url", "image_url": {"url": _png_data_url(imagen_numerada(img, tr, s))}})
    con_img = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": contenido}]
    solo_texto = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": texto}]
    # varios intentos: el router de modelos gratis elige un modelo distinto cada vez
    intentos = []
    fijos = modelo == "openrouter/free" and "openrouter.ai" in base
    if fijos:   # primero modelos concretos que se sabe que responden bien
        intentos += [(con_img if con_imagen else solo_texto, True, MODELOS_GRATIS, None)]
    elif con_imagen:
        intentos.append((con_img, True, modelo, None))
    recordatorio = [{"role": "system", "content": SISTEMA},
                    {"role": "user", "content": texto + "\n\nIMPORTANTE: tu respuesta debe ser SOLO el JSON, "
                                                        "sin ningún texto antes ni después."}]
    if fijos:
        intentos += [(recordatorio, False, modelo, None)]
    else:
        intentos += [(solo_texto, True, modelo, None), (recordatorio, False, modelo, None)]
    errores = []
    import time
    t0 = time.monotonic()
    for mensajes, formato, mod, razon in intentos:
        queda = T_TOTAL - (time.monotonic() - t0)
        if queda < 20:
            errores.append("sin tiempo para más intentos")
            break
        try:
            salida, usado = _llamar(base, clave, mod, mensajes, timeout=int(min(T_INTENTO, queda)),
                                    formato_json=formato, razonamiento=razon)
            ia = _extraer_json(salida)
            return fusionar(tr, res_auto, ia, usado)
        except (CupoAgotado, ClaveNoValida):
            raise
        except Exception as e:
            errores.append(str(e)[:160])
    raise ErrorIA(" | ".join(errores))


def fusionar(tr: Trazado, auto: dict, ia: dict, modelo: str) -> dict:
    """Combina IA + automático. Los raíles 30/31 leídos con seguridad no se tocan."""
    res = {k: (list(v) if isinstance(v, list) else v) for k, v in auto.items()}
    validos = set(tr.redes)
    bornes = auto.get("_borne_rail", {})
    fijos_pos = {rid for rid, b in bornes.items() if b in ("30", "15", "75", "87")}
    fijos_masa = {rid for rid, b in bornes.items() if b == "31"}

    def ent(x):
        try:
            return int(x)
        except Exception:
            return None

    quitar = {ent(x) for x in ia.get("quitar", []) or []} - fijos_pos - fijos_masa
    pos = {p["red_id"]: p for p in auto.get("positivos", []) if p["red_id"] not in quitar}
    mas = {m["red_id"]: m for m in auto.get("masas", []) if m["red_id"] not in quitar}
    for p in ia.get("positivos", []) or []:
        rid = ent(p.get("red_id"))
        if rid in validos and rid not in fijos_masa:
            pos[rid] = {"red_id": rid, "tipo": str(p.get("tipo") or "positivo"),
                        "origen": str(p.get("origen") or pos.get(rid, {}).get("origen", "")),
                        "alimenta": str(p.get("alimenta") or pos.get(rid, {}).get("alimenta", ""))}
            mas.pop(rid, None)
    for m in ia.get("masas", []) or []:
        rid = ent(m.get("red_id"))
        if rid in validos and rid not in fijos_pos:
            mas[rid] = {"red_id": rid, "punto_masa": str(m.get("punto_masa") or mas.get(rid, {}).get("punto_masa", "")),
                        "componentes": str(m.get("componentes") or mas.get(rid, {}).get("componentes", ""))}
            pos.pop(rid, None)
    res["positivos"] = list(pos.values())
    res["masas"] = list(mas.values())
    exp = str(ia.get("explicacion") or "").strip()
    if len(exp) > 40:
        res["explicacion"] = exp
    res["avisos"] = list(auto.get("avisos", [])) + [str(a) for a in (ia.get("avisos") or [])][:6]
    res["_ia"] = modelo
    return res


# ------------------------------------------------------------ inicio de sesión
def url_conexion_openrouter(callback: str = URL_APP) -> str:
    """Enlace para que cada usuario conecte su propia cuenta de OpenRouter (OAuth)."""
    from urllib.parse import quote
    return f"https://openrouter.ai/auth?callback_url={quote(callback, safe='')}"


def canjear_codigo_openrouter(codigo: str) -> str:
    """Cambia el código de la vuelta del inicio de sesión por una clave del usuario."""
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/auth/keys", method="POST",
        data=json.dumps({"code": codigo}).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())["key"]
    except urllib.error.HTTPError as e:
        raise ClaveNoValida(e.read().decode("utf-8", "replace")[:200]) from e
