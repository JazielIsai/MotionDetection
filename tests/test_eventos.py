import unittest

from vigilancia.eventos import Evento

PERSONA = [("person", 0.9, (0, 0, 10, 10))]


def evento(borrar=True):
    return Evento(segundos_sin_movimiento=3, segundos_entre_clasificaciones=1,
                  borrar_sin_confirmar=borrar)


class TestEvento(unittest.TestCase):
    def test_sin_movimiento_no_empieza(self):
        e = evento()
        self.assertFalse(e.registrar_movimiento(0, False))
        self.assertFalse(e.activo)
        self.assertFalse(e.toca_clasificar(0))
        self.assertFalse(e.toca_terminar(100))

    def test_movimiento_empieza_una_sola_vez(self):
        e = evento()
        self.assertTrue(e.registrar_movimiento(0, True))
        self.assertFalse(e.registrar_movimiento(0.1, True))
        self.assertTrue(e.activo)

    def test_clasifica_al_inicio_y_luego_cada_segundo(self):
        e = evento()
        e.registrar_movimiento(5, True)
        self.assertTrue(e.toca_clasificar(5))
        self.assertFalse(e.toca_clasificar(5.5))
        self.assertTrue(e.toca_clasificar(6))

    def test_deja_de_clasificar_al_confirmar(self):
        e = evento()
        e.registrar_movimiento(0, True)
        e.toca_clasificar(0)
        self.assertTrue(e.registrar_clasificacion(PERSONA))
        self.assertFalse(e.toca_clasificar(10))

    def test_sin_clasificador_cualquier_movimiento_confirma(self):
        e = evento()
        e.registrar_movimiento(0, True)
        self.assertTrue(e.registrar_clasificacion([], sin_clasificador=True))

    def test_termina_tras_segundos_sin_movimiento(self):
        e = evento()
        e.registrar_movimiento(0, True)
        e.registrar_movimiento(2, True)
        self.assertFalse(e.toca_terminar(5))   # 3 s exactos: aún no
        self.assertTrue(e.toca_terminar(5.1))

    def test_falsa_alarma_se_descarta(self):
        e = evento()
        e.registrar_movimiento(0, True)
        e.registrar_clasificacion([])
        self.assertFalse(e.terminar())
        self.assertFalse(e.activo)

    def test_confirmado_se_conserva(self):
        e = evento()
        e.registrar_movimiento(0, True)
        e.registrar_clasificacion(PERSONA)
        self.assertTrue(e.terminar())

    def test_conservar_todo_si_no_se_borran_falsas_alarmas(self):
        e = evento(borrar=False)
        e.registrar_movimiento(0, True)
        e.registrar_clasificacion([])
        self.assertTrue(e.terminar())

    def test_evento_nuevo_reinicia_estado(self):
        e = evento()
        e.registrar_movimiento(0, True)
        e.registrar_clasificacion(PERSONA)
        e.terminar()
        self.assertTrue(e.registrar_movimiento(10, True))
        self.assertFalse(e.confirmado)
        self.assertEqual(e.objetos, [])
        self.assertTrue(e.toca_clasificar(10))


if __name__ == "__main__":
    unittest.main()
