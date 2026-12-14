"""Aplicación web: marca positivos y masas en esquemas eléctricos en PDF.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import streamlit as st

from esquemas import textos
from esquemas import ia_libre
from esquemas.ia import MODELOS
from esquemas.pipeline import analizar_pdf
from esquemas.salida import agrupar_positivos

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

# ---------------------------------------- vuelta del inicio de sesión en OpenRouter
_qp = st.query_params
if "code" in _qp and not st.session_state.get("or_clave"):
    try:
        st.session_state["or_clave"] = ia_libre.canjear_codigo_openrouter(_qp["code"])
        st.toast("Cuenta de OpenRouter conectada ✅")
    except Exception:
        st.error("No se pudo conectar la cuenta de OpenRouter. Vuelve a intentarlo.")
    st.query_params.clear()

# ------------------------------------------------------------------ lateral
with st.sidebar:
    st.header("Ajustes")
    paginas_txt = st.text_input("Páginas a analizar", placeholder="automático (p. ej. 2, 5-6)")

    st.subheader("Mejorar con IA (gratis)")
    clave_app = _secreto("OPENROUTER_API_KEY")
    clave_usuario = st.session_state.get("or_clave", "")
    usar_ia_libre = st.toggle("Revisar el resultado con IA", value=bool(clave_app or clave_usuario),
                              help="La IA revisa y corrige lo que ha encontrado el análisis automático y "
                                   "redacta la explicación. Si falla o no hay consultas, se queda el automático.")
    if clave_app:
        st.caption("Usa la cuenta de OpenRouter de esta web (modelos gratuitos, unas 50 consultas al día).")
    if clave_usuario:
        st.success("Conectado con tu cuenta de OpenRouter")
        if st.button("Desconectar mi cuenta"):
            st.session_state.pop("or_clave", None)
            st.rerun()
    else:
        st.link_button("🔑 Conectar con mi cuenta de OpenRouter", ia_libre.url_conexion_openrouter(),
                       help="Gratis. Inicias sesión en OpenRouter y la web usa tus propias consultas "
                            "gratuitas (útil si se han acabado las de hoy).")
    with st.expander("Otra IA con tu propia clave"):
        proveedor = st.selectbox("Servicio", list(ia_libre.PROVEEDORES) + ["Claude (Anthropic, de pago)"])
        clave_manual = st.text_input("Clave de API", type="password", help="Solo se usa en esta sesión; no se guarda.")
        if proveedor.startswith("Claude"):
            nombre_modelo = st.selectbox("Modelo de Claude", list(MODELOS))
            modelo = MODELOS[nombre_modelo]
        else:
            modelo = ""
    st.caption("Con IA, el esquema se envía al servicio elegido; los modelos gratuitos pueden guardar los datos "
               "para mejorar sus modelos. Sin IA, nada sale de esta web.")

    # cuentas a probar en orden (si una agota su cupo, se pasa a la siguiente)
    usar_ia = bool(clave_manual) and proveedor.startswith("Claude")
    api_key = clave_manual if usar_ia else ""
    cuentas = []
    if usar_ia_libre:
        base_or = ia_libre.PROVEEDORES["OpenRouter (modelos gratis)"]
        if clave_app:
            cuentas.append({"nombre": "OpenRouter (cuenta de la web)", "clave": clave_app, "base": base_or["base"],
                            "modelo": base_or["modelo"], "imagen": True})
        if clave_usuario:
            cuentas.append({"nombre": "OpenRouter (tu cuenta)", "clave": clave_usuario, "base": base_or["base"],
                            "modelo": base_or["modelo"], "imagen": True})
        if clave_manual and not usar_ia:
            p = ia_libre.PROVEEDORES[proveedor]
            cuentas.append({"nombre": proveedor, "clave": clave_manual, "base": p["base"],
                            "modelo": p["modelo"], "imagen": p["imagen"]})

# ---------------------------------------------------------------- principal
st.title("⚡ Positivos y masas")
st.write("Sube el PDF (o una captura) de un esquema eléctrico y obtén un PDF con los **positivos** "
         "(rotulador rojo) y las **masas** (azul discontinuo) marcados, más una página con la explicación. "
         "Probado con esquemas tipo HGS y VW (ElsaPro). Gratis; si activas la IA, se usa para revisar el resultado.")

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
                           progreso=lambda f, t: barra.progress(min(1.0, f), text=t), ia_libre=cuentas)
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
    if res.cupo_agotado:
        st.info("Se han acabado las consultas gratuitas de IA de hoy. El resultado de abajo es el automático. "
                "Para usar la IA ahora, conecta tu propia cuenta gratuita de OpenRouter y vuelve a analizar.")
        st.link_button("🔑 Conectar con mi cuenta de OpenRouter", ia_libre.url_conexion_openrouter())
    if res.ia_usada:
        st.caption("Revisado con IA: " + ", ".join(res.ia_usada))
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
                for x in agrupar_positivos(r.get("positivos", [])):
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
