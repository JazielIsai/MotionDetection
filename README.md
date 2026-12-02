<div align="center">

# 📹 MotionDetection

**Convierte cualquier webcam en una cámara de seguridad inteligente.**
Detecta movimiento, confirma con IA que fue una persona y te avisa por Telegram con la foto.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-111F68)](https://docs.ultralytics.com/)
[![Telegram](https://img.shields.io/badge/Alertas-Telegram-26A5E4?logo=telegram&logoColor=white)](https://core.telegram.org/bots)
[![CI](https://github.com/JazielIsai/MotionDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/JazielIsai/MotionDetection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)

[Características](#-características) ·
[Inicio rápido](#-inicio-rápido) ·
[Uso](#-uso) ·
[Telegram](#-alertas-por-telegram) ·
[Cómo funciona](#-cómo-funciona) ·
[Calibrar](#-calibrar)

</div>

<p align="center">
  <img src="docs/demo.gif" alt="Demo: detección de movimiento y confirmación de personas con YOLO11" width="640">
  <br>
  <sub>Video de ejemplo <code>vtest.avi</code> de las <a href="https://github.com/opencv/opencv/tree/4.x/samples/data">muestras de OpenCV</a>. Verde: movimiento · Amarillo: persona confirmada por YOLO.</sub>
</p>

---

## ✨ Características

| | |
|---|---|
| 🎥 **Grabación por eventos** | Guarda un video `.mp4` y una foto `.jpg` con fecha y hora solo mientras hay movimiento. |
| 🤖 **Confirmación con IA** | YOLO11 verifica que fue una persona (o el objeto que elijas) y descarta sombras, cortinas y cambios de luz. |
| 📲 **Alertas por Telegram** | Te envía la foto al celular en segundo plano, con *cooldown* para no saturarte. |
| 🎯 **Zona de interés** | Dibuja con el mouse la región a vigilar; se guarda para la próxima vez. |
| 🙂 **Expresiones faciales** | Muestra en pantalla la emoción detectada (YuNet + MobileFaceNet de OpenCV Zoo). |
| 🖥️ **Panel en vivo** | Estado del sistema, objetos y expresiones sobre el video. También corre sin ventana, como servidor. |

## 🚀 Inicio rápido

**Requisitos:** Python 3.10+ y una webcam (o un archivo de video).

```bash
git clone https://github.com/JazielIsai/MotionDetection.git
cd MotionDetection

# Con uv (recomendado)
uv venv .venv
uv pip install -p .venv/bin/python -e .

# …o con pip
python -m venv .venv
.venv/bin/pip install -e .

source .venv/bin/activate
vigilancia
```

> [!NOTE]
> La primera ejecución descarga los modelos automáticamente: `yolo11n.pt` (~5 MB) y los modelos de cara/expresión en `modelos/`.
> En macOS se te pedirá permiso de cámara para tu terminal o IDE.

## 🕹️ Uso

```bash
vigilancia                      # webcam, con YOLO
vigilancia --sin-yolo           # alerta con cualquier movimiento
vigilancia --fuente video.mp4   # analizar un video en lugar de la cámara
vigilancia --fuente 1           # usar otra cámara
vigilancia --no-expresiones     # sin análisis de expresión facial
vigilancia --sin-ventana        # sin mostrar video (modo servidor)
```

También funciona `python -m vigilancia`. Córrelo desde la carpeta del proyecto:
ahí se leen `.env` y `zona.json`, y se guardan `capturas/` y los modelos.

### 📷 Cámaras compatibles

| Cámara | Ejemplo de `--fuente` |
|---|---|
| Webcam USB o integrada | `0`, `1`, `2`… |
| iPhone como cámara (Continuity Camera en macOS) | Aparece como otro índice: `1` |
| Cámara IP con RTSP (Hikvision, Dahua, Reolink, TP-Link Tapo…) | `"rtsp://usuario:clave@192.168.1.50:554/stream1"` |
| ESP32-CAM o app *IP Webcam* de Android (MJPEG) | `"http://192.168.1.60:81/stream"` |
| Archivo de video | `video.mp4` |

Para no escribir la contraseña de la cámara en la terminal, ponla en `.env`:

```env
CAMARA=rtsp://usuario:clave@192.168.1.50:554/stream1
```

En las cámaras en vivo:
- **Reconexión automática:** si se cae la señal (Wi-Fi, reinicio de la cámara), el programa reintenta cada 5 s (`SEGUNDOS_REINTENTO_CAMARA`) en vez de cerrarse.
- **Sin retraso acumulado:** las cámaras de red se leen en un hilo aparte que conserva solo el cuadro más reciente, aunque YOLO tarde.
- **RTSP por TCP:** evita imágenes rotas por paquetes perdidos.
- **Contraseña oculta:** en la terminal se muestra como `usuario:***`.

> [!TIP]
> La URL exacta del stream depende de la marca. Búscala como "*&lt;marca&gt; RTSP URL*". Muchas cámaras tienen un *substream* de menor resolución (p. ej. `/stream2`), ideal para detección porque consume menos CPU.

### Atajos de teclado

| Tecla | Acción |
|:-----:|--------|
| `q` | Salir |
| `z` | Elegir zona con el mouse (`ENTER` confirma) |
| `x` | Borrar zona |
| `p` | Mostrar u ocultar el panel de información |
| `m` | Ver la máscara de movimiento (útil para calibrar) |

Las capturas se guardan en `capturas/` con el formato `AAAA-MM-DD_HH-MM-SS.{mp4,jpg}`.

## 📲 Alertas por Telegram

1. En Telegram abre **[@BotFather](https://t.me/BotFather)**, envía `/newbot` y sigue los pasos. Te dará un **token**.
2. Abre un chat con tu bot y mándale cualquier mensaje.
3. Visita `https://api.telegram.org/bot<TU_TOKEN>/getUpdates` y busca `"chat":{"id":...}`. Ese número es tu **chat_id**.
4. Copia el archivo de ejemplo y llena tus datos:

   ```bash
   cp .env.ejemplo .env
   ```

   ```env
   TELEGRAM_TOKEN=123456789:ABCdef...
   TELEGRAM_CHAT_ID=123456789
   ```

> [!TIP]
> `.env` está en `.gitignore`: tu token nunca se sube a git. Si no configuras Telegram, el sistema sigue grabando normalmente.

## 🧠 Cómo funciona

### Barato primero, caro después

El detector de movimiento corre en **cada frame** porque es muy barato (restar imágenes).
YOLO es una red neuronal mucho más costosa, así que solo se consulta **cuando ya hay movimiento**
y como máximo una vez por segundo. Esta cascada *filtro barato → filtro caro* es un patrón muy
común en visión por computadora.

```mermaid
flowchart LR
    A[📷 Frame] --> B[Escala de grises<br/>+ blur]
    B --> C[MOG2<br/>sustracción de fondo]
    C --> D[Umbral, dilatar<br/>y contornos]
    D --> E{¿Movimiento<br/>en la zona?}
    E -- No --> A
    E -- Sí --> F[🎥 Grabar video<br/>y foto]
    F --> G{YOLO11<br/>¿es una persona?}
    G -- Sí --> H[📲 Alerta<br/>por Telegram]
    G -- No --> I[🗑️ Descartar video<br/>falsa alarma]
```

### Estructura del proyecto

```
├── pyproject.toml          Dependencias, comando `vigilancia` y configuración de pytest/ruff
├── src/vigilancia/
│   ├── app.py              El ciclo de cada frame: cámara, dibujo y teclado
│   ├── eventos.py          Ciclo de vida de un evento (empezar, confirmar, terminar), sin cámara
│   ├── camara.py           Webcam, archivo o cámara IP: reconexión y lectura sin retraso
│   ├── config.py           Todos los parámetros ajustables, con explicación
│   ├── detector.py         Detección de movimiento (gris → blur → MOG2 → umbral → dilatar → contornos)
│   ├── clasificador.py     YOLO: ¿qué objeto es?
│   ├── zona.py             Selección, guardado y máscara de la zona de interés
│   ├── grabador.py         Videos y fotos con fecha/hora
│   ├── notificador.py      Envío a Telegram en un hilo aparte
│   ├── expresiones.py      Expresión facial en pantalla (no dispara alertas)
│   └── panel.py            Panel con estado y expresiones sobre el video en vivo
├── tests/                  Pruebas de cámara, eventos y expresiones (no necesitan cámara real)
├── scripts/demo_gif.py     Regenera docs/demo.gif
└── .github/workflows/      CI: ruff + pytest en cada push y pull request
```

## 🎛️ Calibrar

Todo se ajusta en [`config.py`](src/vigilancia/config.py), donde cada parámetro tiene su explicación.

| Problema | Solución |
|----------|----------|
| Demasiadas detecciones falsas | Sube `SENSIBILIDAD`, `AREA_MINIMA` o `BLUR`, o define una zona con `z`. |
| No detecta cosas | Baja esos mismos valores. Presiona `m` para ver qué está viendo el detector. |
| Quiero detectar mascotas o autos | Agrégalos a `CLASES_OBJETIVO` (`"cat"`, `"dog"`, `"car"`…). |
| Recibo demasiados mensajes | Sube `SEGUNDOS_ENTRE_ALERTAS`. |
| Quiero conservar todos los videos | Pon `BORRAR_VIDEOS_SIN_CONFIRMAR = False`. |

## 🧪 Pruebas

```bash
uv pip install -p .venv/bin/python -e ".[dev]"   # pytest, ruff y Pillow
.venv/bin/pytest -v
.venv/bin/ruff check .
```

Las mismas verificaciones corren automáticamente en GitHub Actions en cada push y pull request.

## 🛠️ Tecnologías

- [OpenCV](https://opencv.org/): captura de video, sustracción de fondo (MOG2) y modelos ONNX.
- [Ultralytics YOLO11](https://docs.ultralytics.com/): detección de objetos.
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo): YuNet (detección de caras) y MobileFaceNet (expresiones).
- [Telegram Bot API](https://core.telegram.org/bots/api): notificaciones.

## 📄 Licencia

Distribuido bajo la licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
