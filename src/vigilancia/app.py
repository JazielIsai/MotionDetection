"""Sistema de vigilancia con detección de movimiento.

Flujo de un "evento":
  1. El detector ve movimiento     -> empieza a grabar video
  2. Cada segundo se consulta YOLO -> ¿es una persona? (o lo que esté en CLASES_OBJETIVO)
  3. Si se confirma                -> guarda foto anotada y manda alerta por Telegram
  4. N segundos sin movimiento     -> cierra el video (lo borra si nunca se confirmó)

Teclas:  q = salir   z = elegir zona   x = borrar zona   m = ver/ocultar máscara
         p = ver/ocultar panel
"""
import argparse
import time

import cv2

from . import config, panel
from . import zona as zona_mod
from .camara import Camara
from .clasificador import Clasificador
from .detector import DetectorMovimiento
from .eventos import Evento
from .expresiones import AnalizadorExpresiones
from .grabador import Grabador
from .notificador import NotificadorTelegram

VERDE = (0, 255, 0)
ROJO = (0, 0, 255)
AMARILLO = (0, 220, 255)


def parsear_argumentos():
    p = argparse.ArgumentParser(description="Vigilancia con detección de movimiento")
    p.add_argument("--fuente", default=config.CAMARA,
                   help="Índice de cámara (0, 1...), archivo de video o URL "
                        "(rtsp://..., http://...). Por defecto: CAMARA en .env o 0")
    p.add_argument("--sin-yolo", action="store_true", help="Alertar con cualquier movimiento")
    p.add_argument("--sin-ventana", action="store_true", help="Correr sin mostrar video")
    p.add_argument("--expresiones", action=argparse.BooleanOptionalAction,
                   default=config.USAR_EXPRESIONES,
                   help="Mostrar la expresión facial en pantalla")
    return p.parse_args()


def dibujar_objetos(frame, objetos):
    for nombre, conf, (x1, y1, x2, y2) in objetos:
        cv2.rectangle(frame, (x1, y1), (x2, y2), AMARILLO, 2)
        cv2.putText(frame, f"{nombre} {conf:.0%}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMARILLO, 2)


def main():
    args = parsear_argumentos()

    camara = Camara(args.fuente, config.FPS_VIDEO, config.SEGUNDOS_REINTENTO_CAMARA)
    if not camara.abrir():
        consejo = {"local": "En macOS revisa el permiso de cámara para tu terminal/IDE.",
                   "red": "Revisa la URL, usuario/contraseña y que estés en la misma red.",
                   "archivo": "Revisa que la ruta del video exista."}[camara.tipo]
        print(f"No se pudo abrir la fuente {camara.nombre!r}. {consejo}")
        return
    print(f"[camara] Fuente: {camara.nombre} ({camara.tipo})")

    fps = camara.fps
    detector = DetectorMovimiento(config.BLUR, config.SENSIBILIDAD, config.AREA_MINIMA)
    grabador = Grabador(config.CARPETA_CAPTURAS, fps)
    notificador = NotificadorTelegram(config.TELEGRAM_TOKEN, config.TELEGRAM_CHAT_ID,
                                      config.SEGUNDOS_ENTRE_ALERTAS)
    clasificador = None
    if config.USAR_YOLO and not args.sin_yolo:
        clasificador = Clasificador(config.MODELO_YOLO, config.CLASES_OBJETIVO,
                                    config.CONFIANZA_MINIMA)

    expresiones = None
    if args.expresiones and not args.sin_ventana:  # Solo se muestran en pantalla.
        try:
            expresiones = AnalizadorExpresiones(
                config.CARPETA_MODELOS, config.CONFIANZA_CARA, config.CONFIANZA_EXPRESION,
                config.ANCHO_MINIMO_CARA, config.SEGUNDOS_SUAVIZADO)
        except (OSError, RuntimeError, cv2.error) as e:
            # Es un extra: si falla (p. ej. sin internet), la vigilancia sigue.
            print(f"[expresiones] Desactivadas: {e}")

    zona = zona_mod.cargar(config.ARCHIVO_ZONA)
    mascara = None
    mostrar_mascara = False
    mostrar_panel = True

    evento = Evento(config.SEGUNDOS_SIN_MOVIMIENTO, config.SEGUNDOS_ENTRE_CLASIFICACIONES,
                    config.BORRAR_VIDEOS_SIN_CONFIRMAR)
    num_frame = 0
    ultima_expresion = 0.0

    def terminar_evento():
        ruta = grabador.detener(conservar=evento.terminar())
        print(f"[evento] Terminó. Video: {ruta}" if ruta
              else "[evento] Terminó sin confirmar: video descartado.")

    print("Vigilando... (q para salir)")
    try:
        while True:
            ok, frame = camara.leer()
            if not ok:
                if camara.terminada:  # Se acabó el archivo de video.
                    break
                # Cámara desconectada: se reintenta sola. Mientras tanto cerramos el
                # evento abierto (con el reloj real) y dejamos que 'q' siga funcionando.
                if evento.toca_terminar(time.time()):
                    terminar_evento()
                if not args.sin_ventana and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            num_frame += 1
            # En vivo usamos el reloj real. Con un archivo usamos el tiempo DEL video,
            # porque se procesa más rápido que tiempo real y los "3 s sin movimiento"
            # nunca pasarían en el reloj.
            ahora = time.time() if camara.en_vivo else num_frame / fps

            if zona is not None and mascara is None:
                mascara = zona_mod.crear_mascara(frame.shape, zona)

            cajas, binaria = detector.detectar(frame, mascara)
            if num_frame <= config.FRAMES_CALENTAMIENTO:
                cajas = []  # El modelo de fondo todavía está aprendiendo.
            hay_movimiento = bool(cajas)

            # 1. Inicio de evento
            if evento.registrar_movimiento(ahora, hay_movimiento):
                grabador.iniciar(frame)
                print(f"[evento] Movimiento detectado: {grabador.nombre_evento}")

            # 2. Confirmar con YOLO (máximo 1 vez por segundo, y solo hasta confirmar)
            if evento.toca_clasificar(ahora):
                objetos = clasificador.detectar(frame, zona) if clasificador else []
                # 3. Evidencia + alerta
                if evento.registrar_clasificacion(objetos, sin_clasificador=clasificador is None):
                    evidencia = frame.copy()
                    dibujar_objetos(evidencia, objetos)
                    for x, y, w, h in cajas:
                        cv2.rectangle(evidencia, (x, y), (x + w, y + h), VERDE, 2)
                    foto = grabador.guardar_foto(evidencia)
                    que = ", ".join(sorted({o[0] for o in objetos})) or "movimiento"
                    print(f"[evento] Confirmado ({que}). Foto: {foto}")
                    notificador.enviar_foto(foto, f"🚨 {que} detectado - {grabador.nombre_evento}")

            # Se graba el frame limpio (sin rectángulos) como evidencia.
            if grabador.grabando:
                grabador.escribir(frame)

            # 4. Fin de evento
            if evento.toca_terminar(ahora):
                terminar_evento()

            if args.sin_ventana:
                continue

            # --- Dibujo en pantalla ---
            vista = frame.copy()
            if zona is not None:
                zona_mod.dibujar(vista, zona)
            for x, y, w, h in cajas:
                cv2.rectangle(vista, (x, y), (x + w, y + h), VERDE, 2)
            if grabador.grabando:
                dibujar_objetos(vista, evento.objetos)
                ancho = vista.shape[1]
                cv2.circle(vista, (ancho - 80, 20), 8, ROJO, -1)
                cv2.putText(vista, "REC", (ancho - 65, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ROJO, 2)
            if expresiones is not None:
                if ahora - ultima_expresion >= config.SEGUNDOS_ENTRE_EXPRESIONES:
                    ultima_expresion = ahora
                    expresiones.analizar(frame, ahora, zona)
                expresiones.dibujar(vista)
            if mostrar_panel:
                estado = panel.lineas_estado(grabador.grabando, hay_movimiento, evento.confirmado,
                                             evento.objetos, clasificador is not None)
                panel.dibujar(vista, estado, expresiones.caras if expresiones else None,
                              config.CONFIANZA_EXPRESION, ahora)
            cv2.imshow("Vigilancia", vista)
            if mostrar_mascara:
                cv2.imshow("Mascara de movimiento", binaria)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("z"):
                zona = zona_mod.seleccionar(frame)
                zona_mod.guardar(config.ARCHIVO_ZONA, zona)
                mascara = None
            elif tecla == ord("x"):
                zona, mascara = None, None
                zona_mod.guardar(config.ARCHIVO_ZONA, None)
            elif tecla == ord("p"):
                mostrar_panel = not mostrar_panel
            elif tecla == ord("m"):
                mostrar_mascara = not mostrar_mascara
                if not mostrar_mascara:
                    cv2.destroyWindow("Mascara de movimiento")
    except KeyboardInterrupt:
        pass
    finally:
        # Pase lo que pase (q, Ctrl+C o un error), liberamos todo bien.
        # Un evento sin confirmar también se descarta aquí.
        grabador.detener(conservar=evento.conservar)
        camara.liberar()  # <- el "video.relace()" de la versión original ;)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
