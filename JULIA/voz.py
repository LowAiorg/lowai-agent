"""Minimal Vosk C API binding; works with the distribution's Python 3."""
import ctypes
import json
from pathlib import Path


class Recognizer:
    def __init__(self, library, model_path):
        self.lib = lib = ctypes.CDLL(str(library))
        lib.vosk_set_log_level.argtypes = [ctypes.c_int]
        lib.vosk_model_new.argtypes = [ctypes.c_char_p]
        lib.vosk_model_new.restype = ctypes.c_void_p
        lib.vosk_model_free.argtypes = [ctypes.c_void_p]
        lib.vosk_recognizer_new.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.vosk_recognizer_new.restype = ctypes.c_void_p
        lib.vosk_recognizer_free.argtypes = [ctypes.c_void_p]
        lib.vosk_recognizer_accept_waveform.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.vosk_recognizer_accept_waveform.restype = ctypes.c_int
        for name in ('vosk_recognizer_result', 'vosk_recognizer_final_result'):
            func = getattr(lib, name)
            func.argtypes = [ctypes.c_void_p]
            func.restype = ctypes.c_char_p
        lib.vosk_set_log_level(-1)
        self.model = lib.vosk_model_new(str(Path(model_path)).encode())
        if not self.model:
            raise RuntimeError('No se pudo cargar el modelo de voz')
        self.recognizer = lib.vosk_recognizer_new(self.model, 16000)
        if not self.recognizer:
            lib.vosk_model_free(self.model)
            raise RuntimeError('No se pudo iniciar el reconocimiento de voz')

    def accept(self, data):
        if self.lib.vosk_recognizer_accept_waveform(self.recognizer, data, len(data)):
            return self._text(self.lib.vosk_recognizer_result(self.recognizer))
        return ''

    def final(self):
        return self._text(self.lib.vosk_recognizer_final_result(self.recognizer))

    @staticmethod
    def _text(result):
        return json.loads(result.decode('utf-8')).get('text', '')

    def close(self):
        if self.recognizer:
            self.lib.vosk_recognizer_free(self.recognizer)
            self.recognizer = None
        if self.model:
            self.lib.vosk_model_free(self.model)
            self.model = None
