"""Fuentes de video: webcam, archivo o cámara de red (RTSP / HTTP).

Cada tipo de fuente se comporta distinto:

  archivo  Se lee cuadro por cuadro. Cuando se acaba, el programa termina.
  local    Webcam USB/integrada (índice 0, 1...). Si se desconecta, se reintenta.
  red      Cámara IP (rtsp://, http://...). Un hilo aparte lee sin parar y se queda
           solo con el cuadro más reciente: así, si YOLO tarda, no se acumula retraso.
           Si la conexión se cae (Wi-Fi), se reconecta sola.

Las webcams locales se leen en el hilo principal porque en macOS el permiso
de cámara debe pedirse desde ahí.
"""
import os
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

ARCHIVO, LOCAL, RED = "archivo", "local", "red"
_ESQUEMAS_RED = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def normalizar_fuente(fuente: str | int) -> str | int:
    """"0" desde la terminal o el .env llega como texto: lo convertimos a número."""
    if isinstance(fuente, str) and fuente.strip().isdigit():
        return int(fuente)
    return fuente.strip() if isinstance(fuente, str) else fuente


def tipo_fuente(fuente: str | int) -> str:
    if isinstance(fuente, int):
        return LOCAL
    if fuente.lower().startswith(_ESQUEMAS_RED):
        return RED
    return ARCHIVO


def ocultar_clave(fuente: str | int) -> str:
    """rtsp://admin:secreto@ip -> rtsp://admin:***@ip, para no imprimir contraseñas."""
    texto = str(fuente)
    if "://" not in texto or "@" not in texto:
        return texto
    esquema, resto = texto.split("://", 1)
    credenciales, servidor = resto.split("@", 1)
    usuario = credenciales.split(":", 1)[0]
    return f"{esquema}://{usuario}:***@{servidor}"


def fps_valido(fps: float, por_defecto: float) -> float:
    """Muchas cámaras IP reportan 0 o valores absurdos (90000): usamos uno razonable."""
    return fps if 1 <= fps <= 120 else por_defecto


def _abrir_opencv(fuente: str | int) -> cv2.VideoCapture:
    if tipo_fuente(fuente) == RED:
        # RTSP por TCP: un poco más de latencia, pero sin imágenes rotas por paquetes perdidos.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        return cv2.VideoCapture(fuente, cv2.CAP_FFMPEG)
    return cv2.VideoCapture(fuente)


class Camara:
    def __init__(self, fuente: str | int, fps_por_defecto: float = 20,
                 segundos_reintento: float = 5.0,
                 abrir: Callable[[str | int], cv2.VideoCapture] = _abrir_opencv):
        self.fuente = normalizar_fuente(fuente)
        self.tipo = tipo_fuente(self.fuente)
        self.segundos_reintento = segundos_reintento
        self._abrir = abrir
        self._fps_por_defecto = fps_por_defecto
        self.fps = fps_por_defecto
        self.terminada = False  # Solo los archivos terminan.
        self._cap: cv2.VideoCapture | None = None
        self._ultimo_intento = -float("inf")
        self._conectada_antes = False
        # Solo para cámaras de red:
        self._hilo: threading.Thread | None = None
        self._detener = threading.Event()
        self._nuevo = threading.Condition()
        self._frame: np.ndarray | None = None
        self._num_frame = 0
        self._entregado = 0

    @property
    def en_vivo(self) -> bool:
        return self.tipo != ARCHIVO

    @property
    def nombre(self) -> str:
        return ocultar_clave(self.fuente)

    def abrir(self) -> bool:
        """Abre la fuente. Devuelve False si no se pudo (p. ej. URL o permiso incorrecto)."""
        if not self._conectar():
            return False
        if self.tipo == RED:
            self._hilo = threading.Thread(target=self._leer_en_segundo_plano, daemon=True)
            self._hilo.start()
        return True

    def leer(self, espera: float = 1.0) -> tuple[bool, np.ndarray | None]:
        """Devuelve (True, frame) o (False, None) si no hay cuadro.

        Con False, revisa `terminada`: True = se acabó el archivo; False = la cámara
        se desconectó y se está reintentando (vuelve a llamar a leer()).
        """
        if self.tipo == RED:
            return self._leer_de_red(espera)
        if self._cap is None:  # Webcam desconectada: reintentar cada N segundos.
            if not self._conectar():
                time.sleep(min(espera, 0.5))
                return False, None
        ok, frame = self._cap.read()
        if ok:
            return True, frame
        if self.tipo == ARCHIVO:
            self.terminada = True
        else:
            print(f"[camara] Se perdió la señal de {self.nombre}. Reintentando...")
            self._soltar()
        return False, None

    def liberar(self) -> None:
        self._detener.set()
        if self._hilo is not None:
            self._hilo.join(timeout=2)
        self._soltar()

    # --- interno ----------------------------------------------------------
    def _conectar(self) -> bool:
        ahora = time.monotonic()
        if ahora - self._ultimo_intento < self.segundos_reintento:
            return False
        self._ultimo_intento = ahora
        cap = self._abrir(self.fuente)
        if not cap.isOpened():
            cap.release()
            return False
        if self.tipo == RED:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Algunos backends lo ignoran; el hilo lo cubre.
        self._cap = cap
        self.fps = fps_valido(cap.get(cv2.CAP_PROP_FPS), self._fps_por_defecto)
        if self._conectada_antes:
            print(f"[camara] Reconectada: {self.nombre}")
        self._conectada_antes = True
        return True

    def _soltar(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _leer_en_segundo_plano(self) -> None:
        while not self._detener.is_set():
            if self._cap is None:
                if not self._conectar():
                    self._detener.wait(0.5)
                continue
            ok, frame = self._cap.read()
            if not ok:
                print(f"[camara] Se perdió la señal de {self.nombre}. Reintentando...")
                self._soltar()
                continue
            with self._nuevo:
                self._frame = frame
                self._num_frame += 1
                self._nuevo.notify_all()

    def _leer_de_red(self, espera: float) -> tuple[bool, np.ndarray | None]:
        with self._nuevo:
            # Espera un cuadro NUEVO: no procesar dos veces el mismo.
            if not self._nuevo.wait_for(lambda: self._num_frame > self._entregado, espera):
                return False, None
            self._entregado = self._num_frame
            return True, self._frame
