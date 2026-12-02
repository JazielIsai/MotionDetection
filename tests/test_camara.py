import time
import unittest

import numpy as np

from vigilancia import camara as cam


class CapturaFalsa:
    """Imita cv2.VideoCapture: entrega `n` cuadros y luego falla (desconexión/fin)."""

    def __init__(self, n=3, abierta=True, fps=30.0, pausa=0.0):
        self.n, self.abierta, self._fps, self.pausa = n, abierta, fps, pausa
        self.leidos = 0

    def isOpened(self):
        return self.abierta

    def read(self):
        time.sleep(self.pausa)
        if self.leidos >= self.n:
            return False, None
        self.leidos += 1
        return True, np.full((4, 4, 3), self.leidos, np.uint8)

    def get(self, _prop):
        return self._fps

    def set(self, *_):
        return True

    def release(self):
        self.abierta = False


def fabrica(*capturas):
    """Devuelve una función 'abrir' que entrega las capturas en orden."""
    pendientes = list(capturas)
    return lambda _fuente: pendientes.pop(0) if pendientes else CapturaFalsa(abierta=False)


class TestFuente(unittest.TestCase):
    def test_tipo_fuente(self):
        self.assertEqual(cam.tipo_fuente(0), cam.LOCAL)
        self.assertEqual(cam.tipo_fuente("video.mp4"), cam.ARCHIVO)
        self.assertEqual(cam.tipo_fuente("rtsp://1.2.3.4/s"), cam.RED)
        self.assertEqual(cam.tipo_fuente("HTTP://1.2.3.4:81/stream"), cam.RED)

    def test_normalizar(self):
        self.assertEqual(cam.normalizar_fuente("1"), 1)
        self.assertEqual(cam.normalizar_fuente(" 0 "), 0)
        self.assertEqual(cam.normalizar_fuente("video.mp4"), "video.mp4")

    def test_ocultar_clave(self):
        self.assertEqual(cam.ocultar_clave("rtsp://admin:secreto@10.0.0.2:554/s"),
                         "rtsp://admin:***@10.0.0.2:554/s")
        self.assertEqual(cam.ocultar_clave("rtsp://10.0.0.2/s"), "rtsp://10.0.0.2/s")
        self.assertEqual(cam.ocultar_clave(0), "0")

    def test_fps_valido(self):
        self.assertEqual(cam.fps_valido(25, 20), 25)
        self.assertEqual(cam.fps_valido(0, 20), 20)
        self.assertEqual(cam.fps_valido(90000, 20), 20)


class TestCamara(unittest.TestCase):
    def test_no_abre(self):
        c = cam.Camara(0, abrir=fabrica(CapturaFalsa(abierta=False)))
        self.assertFalse(c.abrir())

    def test_archivo_termina(self):
        c = cam.Camara("video.mp4", abrir=fabrica(CapturaFalsa(n=2)))
        self.assertTrue(c.abrir())
        self.assertFalse(c.en_vivo)
        self.assertTrue(c.leer()[0])
        self.assertTrue(c.leer()[0])
        self.assertFalse(c.leer()[0])
        self.assertTrue(c.terminada)

    def test_webcam_se_reconecta(self):
        c = cam.Camara(0, segundos_reintento=0, abrir=fabrica(CapturaFalsa(n=1), CapturaFalsa(n=1)))
        self.assertTrue(c.abrir())
        self.assertTrue(c.leer()[0])
        ok, _ = c.leer()           # Se desconecta...
        self.assertFalse(ok)
        self.assertFalse(c.terminada)
        self.assertTrue(c.leer()[0])  # ...y vuelve.

    def test_webcam_espera_entre_reintentos(self):
        c = cam.Camara(0, segundos_reintento=60,
                       abrir=fabrica(CapturaFalsa(n=0), CapturaFalsa(n=5)))
        c.abrir()
        self.assertFalse(c.leer(espera=0.01)[0])  # Se cae.
        self.assertFalse(c.leer(espera=0.01)[0])  # No reintenta antes de 60 s.

    def test_red_entrega_el_cuadro_mas_reciente(self):
        captura = CapturaFalsa(n=1000, pausa=0.001)
        c = cam.Camara("rtsp://x/s", abrir=fabrica(captura))
        self.assertTrue(c.abrir())
        try:
            time.sleep(0.1)  # Simula que procesar un cuadro tarda (YOLO).
            ok, frame = c.leer()
            self.assertTrue(ok)
            self.assertGreater(int(frame[0, 0, 0]), 5)  # Se saltó los cuadros viejos.
        finally:
            c.liberar()

    def test_red_se_reconecta(self):
        c = cam.Camara("rtsp://x/s", segundos_reintento=0,
                       abrir=fabrica(CapturaFalsa(n=1), CapturaFalsa(n=1000, pausa=0.001)))
        self.assertTrue(c.abrir())
        try:
            self.assertTrue(c.leer(espera=1)[0])
            self.assertTrue(c.leer(espera=2)[0])  # Llega tras la reconexión.
            self.assertFalse(c.terminada)
        finally:
            c.liberar()

    def test_red_sin_cuadros_no_termina(self):
        c = cam.Camara("rtsp://x/s", segundos_reintento=60, abrir=fabrica(CapturaFalsa(n=0)))
        self.assertTrue(c.abrir())
        try:
            self.assertFalse(c.leer(espera=0.05)[0])
            self.assertFalse(c.terminada)
        finally:
            c.liberar()


if __name__ == "__main__":
    unittest.main()
