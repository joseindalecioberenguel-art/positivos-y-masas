# ⚡ Positivos y masas

Sube el **PDF o una captura (JPG/PNG) de un esquema eléctrico** y recibe un PDF con:

- los **positivos** marcados con rotulador rojo: el raíl 30/15 y el cable que sale de cada fusible,
- las **masas** en azul discontinuo: el raíl 31, todos sus cables y los puntos de masa (G03, G29…),
- los **fusibles** y **puntos de masa** recuadrados y rotulados,
- una **página final con la explicación**: qué alimenta cada fusible y dónde toma masa cada componente. Usa las descripciones de la leyenda del propio PDF.

**Gratis y sin límites.** El análisis es automático: visión artificial y OCR que se ejecutan en el propio servidor. No usa ninguna IA de pago y no envía el esquema a ningún servicio externo.

## Cómo funciona

1. **Imagen.** Se extrae el esquema del PDF a su resolución original o, si es vectorial, se renderiza la página.
2. **Trazado de cables (OpenCV).** Separa los cables de los componentes. Reconstruye los tramos que quedan cortados por los códigos de cable impresos encima. Distingue los cruces sin punto, que no conectan, de los empalmes. Agrupa los cables en redes y detecta los raíles 30 y 31.
3. **Lectura de rótulos (RapidOCR, local).** Lee fusibles (F11 15A, MF5 60A, SB3…), componentes (A20b, M28…), bornes (30, 31) y puntos de masa (G03…). En PDF vectoriales usa directamente su texto.
4. **Interpretación por reglas.**
   - Raíl 30/15: positivo.
   - Raíl 31: masa.
   - Cable que sale junto a cada fusible: positivo tras fusible.
   - Se identifican los componentes a los que llega cada cable.
5. **Salida.** Se dibuja encima del PDF original, en vectorial y respetando los recortes de las vistas ampliadas, y se añade el informe.

### Mejora con IA (opcional y gratuita)

Además del análisis automático, la web puede pedir a una IA que **revise y corrija** el resultado y redacte la explicación. La IA recibe lo que ya ha encontrado el análisis automático (cables numerados, rótulos cercanos, componentes, fusibles y leyenda) y, si el modelo lo admite, la imagen del esquema con las redes numeradas.

- **Por defecto** usa la clave de OpenRouter de la web (secreto `OPENROUTER_API_KEY`) con el router de modelos gratuitos `openrouter/free`: unas 50 consultas al día sin coste.
- Si se acaban, el botón **«Conectar con mi cuenta de OpenRouter»** permite iniciar sesión con una cuenta propia (gratis) y seguir con sus consultas.
- En **«Otra IA con tu propia clave»** se puede usar DeepSeek, Mistral o Claude con la clave de cada uno.
- Si la IA falla o no hay consultas, siempre queda el resultado automático.

Con IA el esquema se envía al servicio elegido, y los modelos gratuitos pueden usar los datos para mejorar sus modelos. Sin IA, nada sale de la web.

## Uso local (Windows)

1. Instala **Python 3.11** desde python.org y marca «Add Python to PATH».
2. Doble clic en `iniciar_windows.bat`. La primera vez instala todo (unos minutos); después abre la app en el navegador.

Instalación manual (cualquier sistema):

```bash
pip install -r requirements.txt
streamlit run app.py
```

Línea de comandos:

```bash
python analizar.py esquema.pdf                 # análisis automático y gratuito
python analizar.py esquema.pdf -p 2 -o marcado.pdf
```

## Publicación gratuita (Streamlit Community Cloud)

1. Sube esta carpeta a un repositorio **público** de GitHub.
2. En https://share.streamlit.io inicia sesión con GitHub y pulsa **Create app**. Elige el repositorio, la rama `main` y el archivo `app.py`.
3. `requirements.txt` y `packages.txt` ya dicen qué instalar. En unos minutos la app queda en `https://<nombre>.streamlit.app` y se comparte con ese enlace.

Es gratis: Streamlit Community Cloud no tiene plan de pago y admite apps públicas ilimitadas. La app se duerme tras 12 horas sin visitas; la siguiente visita tarda un minuto en despertarla.

También incluye un `Dockerfile` por si algún día se quiere alojar en otro servicio.

## Estructura

```
app.py                Interfaz web (Streamlit)
analizar.py           Línea de comandos
Dockerfile            Imagen Docker opcional
esquemas/
  pdf_io.py           Lectura del PDF, imagen nativa, paso píxel ⇄ página, zona visible
  trazado.py          Visión por computador: cables, puentes, cruces, redes, raíles
  textos.py           Textos: capa del PDF u OCR (RapidOCR); leyenda de componentes
  reglas.py           Interpretación automática: fusibles, positivos, masas, explicación
  ia_libre.py         (Opcional) revisión con IA: OpenRouter gratis, DeepSeek, Mistral; inicio de sesión OpenRouter
  ia.py               (Opcional) análisis con Claude usando la clave del usuario
  pipeline.py         Orquestación
  salida.py           Dibujo sobre el PDF, leyenda y página de explicación
pruebas/              Respuesta de ejemplo para probar el modo IA sin gastar
```

## Limitaciones

- Probado con esquemas HGS (raíles 30/31, fusibles F/MF) y VW ElsaPro/Erwin (fusibles SA–SF, masas marrones `br`, puntos de masa numerados de la leyenda). Funciona mejor con trazo ortogonal y rótulos legibles. Con escaneos de baja calidad o esquemas muy densos puede unir o cortar algún cable, y el informe avisa de lo que no ha podido leer.
- Un cruce de cables **sin punto** se trata como no conectado (convención habitual).
- El OCR puede confundir algún carácter (p. ej. 60A/80A): contrasta los amperajes con el esquema.
- **Revisa siempre el resultado** con el esquema original antes de medir o intervenir en un vehículo.
- Los esquemas de bases de datos comerciales (HGS, Autodata…) tienen derechos de autor: úsalos según su licencia.
