"""Aplicación web: marca positivos y masas en esquemas eléctricos en PDF.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import streamlit as st

from esquemas import textos
from esquemas.ia import MODELOS
from esquemas.pipeline import analizar_pdf

MAX_MB = 40

st.set_page_config(page_title="Positivos y masas", page_icon="⚡", layout="wide")


def _secreto(nombre: str) -> str:
    try:
        v = st.secrets.get(nombre, "")
    except Exception:
        v = ""
    return v or os.environ.get(nombre, "")


def _paginas(texto: str, n: int):
    """'2, 5-7' -> [1, 4, 5, 6] (índices 0-based). Vacío = automático."""
    texto = (texto or "").replace(" ", "")
    if not texto:
        return None
    sal = set()
    for trozo in texto.split(","):
        if "-" in trozo:
            a, b = trozo.split("-", 1)
            sal.update(range(int(a) - 1, int(b)))
        elif trozo:
            sal.add(int(trozo) - 1)
    return sorted(p for p in sal if 0 <= p < n)


# --------------------------------------------------------- acceso (opcional)
clave_app = _secreto("APP_PASSWORD")
if clave_app and not st.session_state.get("dentro"):
    st.title("⚡ Positivos y masas")
    pw = st.text_input("Contraseña de acceso", type="password")
    if st.button("Entrar"):
        st.session_state["dentro"] = pw == clave_app
        if not st.session_state["dentro"]:
            st.error("Contraseña incorrecta.")
        st.rerun()
    st.stop()

# ------------------------------------------------------------------ lateral
with st.sidebar:
    st.header("Ajustes")
    paginas_txt = st.text_input("Páginas a analizar", placeholder="automático (p. ej. 2, 5-6)")
    st.caption("El análisis es **automático y gratuito**: no se envía el esquema a ningún servicio.")
    with st.expander("Opcional: análisis con IA (tu propia clave de Claude)"):
        st.caption("Solo si quieres una explicación redactada por IA. Tiene coste en tu cuenta de "
                   "Anthropic. No es necesario para marcar positivos y masas.")
        clave_servidor = _secreto("ANTHROPIC_API_KEY")
        api_key = clave_servidor or st.text_input("Clave de API de Anthropic", type="password",
                                                   help="Se usa solo en esta sesión y no se guarda.")
        nombre_modelo = st.selectbox("Modelo", list(MODELOS))
        modelo = MODELOS[nombre_modelo]
    usar_ia = bool(api_key)
    if usar_ia:
        st.info("Se usará la IA con la clave indicada.")

# ---------------------------------------------------------------- principal
st.title("⚡ Positivos y masas")
st.write("Sube el PDF (o una captura) de un esquema eléctrico y obtén un PDF con los **positivos** "
         "(rotulador rojo) y las **masas** (rojo discontinuo) marcados, más una página con la explicación. "
         "Probado con esquemas tipo HGS y VW (ElsaPro). Gratis y sin enviar el esquema a ningún servicio externo.")

archivo = st.file_uploader("Esquema eléctrico (PDF o imagen JPG/PNG)", type=["pdf", "jpg", "jpeg", "png"])
if archivo is not None and archivo.size > MAX_MB * 1024 * 1024:
    st.error(f"El archivo supera {MAX_MB} MB.")
    archivo = None

if archivo and st.button("Analizar", type="primary"):
    datos = archivo.getvalue()
    try:
        from esquemas.pipeline import abrir_documento
        n_pag = abrir_documento(datos).page_count
        paginas = _paginas(paginas_txt, n_pag)
    except ValueError:
        st.error("Formato de páginas no válido. Ejemplo: 2, 5-6")
        st.stop()
    except Exception:
        st.error("No se ha podido abrir el archivo (¿es un PDF o una imagen válida?).")
        st.stop()

    barra = st.progress(0.0, text="Empezando…")
    try:
        res = analizar_pdf(datos, paginas=paginas, usar_ia=usar_ia, api_key=api_key, modelo=modelo,
                           progreso=lambda f, t: barra.progress(min(1.0, f), text=t))
    except Exception as e:  # errores de API, PDF raro...
        nombre = type(e).__name__
        if "Authentication" in nombre:
            st.error("La clave de API no es válida.")
        elif "RateLimit" in nombre:
            st.error("Se ha alcanzado el límite de uso de la API. Espera un momento y vuelve a intentarlo.")
        elif "Connection" in nombre or "Timeout" in nombre:
            st.error("No se ha podido conectar con la API de Claude.")
        else:
            st.error(f"Error durante el análisis: {e}")
        st.stop()
    barra.empty()
    st.session_state["res"] = res
    st.session_state["nombre"] = Path(archivo.name).stem

res = st.session_state.get("res")
if res:
    for a in res.avisos:
        st.warning(a)
    if res.imagenes:
        st.download_button("⬇️ Descargar PDF marcado", res.pdf,
                           file_name=f"{st.session_state['nombre']}_positivos_y_masas.pdf",
                           mime="application/pdf", type="primary")
        doc = pymupdf.open(stream=res.pdf, filetype="pdf")
        for ri in res.imagenes:
            # página donde mejor se ve la imagen
            p = ri.paginas[0]
            pix = doc[p].get_pixmap(matrix=pymupdf.Matrix(2, 2))
            st.image(pix.tobytes("png"), caption=f"Página {p + 1}", width="stretch")
            r = ri.resultado
            st.subheader("Explicación")
            st.write(r.get("explicacion", ""))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Positivos**")
                for x in r.get("positivos", []):
                    st.markdown(f"- {x.get('tipo', '')}: {x.get('origen', '')} → {x.get('alimenta', '')}")
            with c2:
                st.markdown("**Masas**")
                for x in r.get("masas", []):
                    st.markdown(f"- {x.get('punto_masa', '')}: {x.get('componentes', '')}")
            for a in r.get("avisos", []) or []:
                st.info(a)
        if res.uso:
            ent = sum(u.get("entrada", 0) for u in res.uso)
            sal = sum(u.get("salida", 0) for u in res.uso)
            st.caption(f"Consumo de la API: {ent:,} tokens de entrada y {sal:,} de salida.".replace(",", "."))

st.divider()
st.caption("El resultado es una ayuda para leer el esquema: compruébalo siempre con el original "
           "antes de medir o intervenir en el vehículo. Los esquemas de fabricantes y bases de datos "
           "comerciales tienen derechos de autor; úsalos según su licencia.")
