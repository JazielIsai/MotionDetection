"""Ciclo de vida de un evento de vigilancia.

Aquí solo vive la LÓGICA (cuándo empieza, cuándo se clasifica, cuándo termina y si
se conserva el video). No toca la cámara, archivos ni la pantalla, así que se puede
probar con números: ver tests/test_eventos.py.

  1. Hay movimiento y no hay evento        -> empieza (se debe empezar a grabar)
  2. Evento sin confirmar, pasó 1 s         -> toca consultar a YOLO
  3. YOLO encontró algo objetivo            -> confirmado (foto + alerta)
  4. N segundos sin movimiento              -> termina; se conserva solo si se confirmó
"""
import math


class Evento:
    def __init__(self, segundos_sin_movimiento: float, segundos_entre_clasificaciones: float,
                 borrar_sin_confirmar: bool = True):
        self.segundos_sin_movimiento = segundos_sin_movimiento
        self.segundos_entre_clasificaciones = segundos_entre_clasificaciones
        self.borrar_sin_confirmar = borrar_sin_confirmar
        self.activo = False
        self.confirmado = False
        self.objetos: list = []
        self._ultimo_movimiento = -math.inf
        self._ultima_clasificacion = -math.inf

    def registrar_movimiento(self, ahora: float, hay_movimiento: bool) -> bool:
        """Anota el movimiento de este frame. Devuelve True si empieza un evento nuevo."""
        if not hay_movimiento:
            return False
        self._ultimo_movimiento = ahora
        if self.activo:
            return False
        self.activo, self.confirmado, self.objetos = True, False, []
        self._ultima_clasificacion = -math.inf  # Clasificar en cuanto empieza.
        return True

    def toca_clasificar(self, ahora: float) -> bool:
        """¿Hay que consultar a YOLO en este frame? (máximo 1 vez por intervalo)."""
        if not self.activo or self.confirmado:
            return False
        if ahora - self._ultima_clasificacion < self.segundos_entre_clasificaciones:
            return False
        self._ultima_clasificacion = ahora
        return True

    def registrar_clasificacion(self, objetos: list, sin_clasificador: bool = False) -> bool:
        """Guarda lo que vio YOLO. Devuelve True si el evento quedó confirmado.

        sin_clasificador=True (modo --sin-yolo): cualquier movimiento confirma.
        """
        self.objetos = objetos
        self.confirmado = sin_clasificador or bool(objetos)
        return self.confirmado

    def toca_terminar(self, ahora: float) -> bool:
        return self.activo and ahora - self._ultimo_movimiento > self.segundos_sin_movimiento

    @property
    def conservar(self) -> bool:
        """¿Se guarda el video? Solo si se confirmó (o si no borramos falsas alarmas)."""
        return self.confirmado or not self.borrar_sin_confirmar

    def terminar(self) -> bool:
        """Cierra el evento. Devuelve si el video debe conservarse."""
        conservar = self.conservar
        self.activo = False
        return conservar
