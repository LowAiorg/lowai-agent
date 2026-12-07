import unittest

import benchmark_models


class BenchmarkResultTests(unittest.TestCase):
    def test_requires_all_answers_and_gpu_capability(self):
        ready = {'type': 'ready', 'gpu_offload_supported': False}
        answer = {'type': 'plan', 'text': 'Hola',
                  'usage': {'tokens_per_second': 3.0, 'completion_tokens': 2}}
        incomplete = benchmark_models.summarize([ready, answer], 0, 1, 2, 0)
        self.assertEqual(incomplete['status'], 'failed')
        gpu = benchmark_models.summarize([ready, answer], 0, 0, 1, 10)
        self.assertEqual(gpu['status'], 'failed')
        self.assertTrue(any('GPU' in error for error in gpu['errors']))

    def test_warmup_is_excluded_and_backend_errors_are_not_hidden(self):
        ready = {'type': 'ready', 'gpu_offload_supported': True}
        def answer(rate):
            return {'type': 'plan', 'text': 'respuesta',
                    'usage': {'tokens_per_second': rate, 'completion_tokens': 5}}
        events = [ready, answer(100), answer(2), answer(4), answer(6)]
        result = benchmark_models.summarize(events, 0, 1, 3, 10)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['median_tokens_per_second'], 4)
        self.assertEqual(len(result['samples']), 3)
        events.append({'type': 'error', 'text': 'fallo'})
        self.assertEqual(benchmark_models.summarize(events, 0, 1, 3, 10)['status'], 'failed')
