"""Genera docs/demo.gif pasando un video por el pipeline real (sin grabar en capturas/).

Uso:  python scripts/demo_gif.py vtest.avi docs/demo.gif
      (vtest.avi: https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi)
Requiere: pip install -e ".[dev]"   (incluye Pillow)
"""
import sys

import cv2
from PIL import Image

from vigilancia import config, panel
from vigilancia.app import ROJO, VERDE, dibujar_objetos
from vigilancia.clasificador import Clasificador
from vigilancia.detector import DetectorMovimiento

video, salida = sys.argv[1], sys.argv[2]
INICIO, FIN, CADA, ANCHO = 40, 340, 3, 520   # frames 40..340, 1 de cada 3, ancho en px

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 10
# Área mínima 0.2 %: en vtest.avi la cámara está lejos y las personas se ven pequeñas.
det = DetectorMovimiento(config.BLUR, config.SENSIBILIDAD, 0.002)
cla = Clasificador(config.MODELO_YOLO, config.CLASES_OBJETIVO, config.CONFIANZA_MINIMA)
frames, n, ult_cla, objetos = [], 0, -99.0, []
while n < FIN:
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    ahora = n / fps
    cajas, _ = det.detectar(frame)
    if n <= config.FRAMES_CALENTAMIENTO:
        cajas = []
    mov = bool(cajas)
    if mov and n % CADA == 0:  # demo: YOLO en cada frame mostrado
        ult_cla, objetos = ahora, cla.detectar(frame)
    if not mov:
        objetos = []
    if n < INICIO or n % CADA:
        continue
    vista = frame.copy()
    for x, y, w, h in cajas:
        cv2.rectangle(vista, (x, y), (x + w, y + h), VERDE, 2)
    if mov:
        dibujar_objetos(vista, objetos)
        a = vista.shape[1]
        cv2.circle(vista, (a - 80, 20), 8, ROJO, -1)
        cv2.putText(vista, "REC", (a - 65, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ROJO, 2)
    confirmado = bool(objetos)
    panel.dibujar(vista, panel.lineas_estado(mov, mov, confirmado, objetos, True), None,
                  config.CONFIANZA_EXPRESION, ahora)
    h = int(vista.shape[0] * ANCHO / vista.shape[1])
    vista = cv2.resize(vista, (ANCHO, h), interpolation=cv2.INTER_AREA)
    frames.append(Image.fromarray(cv2.cvtColor(vista, cv2.COLOR_BGR2RGB)))

pal = frames[len(frames) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(salida, save_all=True, append_images=q[1:], duration=int(1000 * CADA / fps),
          loop=0, optimize=True)
print(len(q), "frames ->", salida)
