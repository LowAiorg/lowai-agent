import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark_quality


GOOD_LRU = '''```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity")
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key: int, value: int) -> None:
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
```'''


class BenchmarkQualityTests(unittest.TestCase):
    def test_opencl_reference_requires_explicit_selection(self):
        args = SimpleNamespace(context=2048, max_tokens=512, threads=4,
                               batch=256, backend="opencl_gen9")
        with patch.dict("os.environ", IH_OPENCL_SMOLLM3="0"):
            env = benchmark_quality.engine_env("/tmp", Path("test.gguf"), args)
            self.assertNotIn("IH_OPENCL_SMOLLM3", env)
            args.smollm3_opencl_reference = True
            env = benchmark_quality.engine_env("/tmp", Path("test.gguf"), args)
            self.assertEqual(env["IH_OPENCL_SMOLLM3"], "0")

    def test_opencl_flags_and_draft_are_isolated(self):
        args = SimpleNamespace(context=2048, max_tokens=1024, threads=4,
                               batch=256, backend="opencl_gen9")
        with patch.dict("os.environ", IH_OPENCL_PACK_Q6="1", GENESYS_OPENCL_GREEDY="0",
                        GENESYS_SPECULATIVE_MODEL="other", GENESYS_TRACE_TOKEN_IDS="1"):
            env = benchmark_quality.engine_env("/tmp", Path("test.gguf"), args)
            self.assertNotIn("IH_OPENCL_PACK_Q6", env)
            self.assertNotIn("GENESYS_OPENCL_GREEDY", env)
            self.assertNotIn("GENESYS_SPECULATIVE_MODEL", env)
            self.assertNotIn("GENESYS_TRACE_TOKEN_IDS", env)
            args.opencl_pack_q6 = False
            args.opencl_interleave_q4 = True
            args.opencl_greedy = True
            args.speculative_model = Path("draft.gguf")
            args.speculative_tokens = 8
            args.trace_token_ids = True
            env = benchmark_quality.engine_env("/tmp", Path("test.gguf"), args)
            self.assertEqual(env["IH_OPENCL_PACK_Q6"], "0")
            self.assertEqual(env["IH_OPENCL_INTERLEAVE_Q4"], "1")
            self.assertEqual(env["GENESYS_OPENCL_GREEDY"], "1")
            self.assertEqual(env["GENESYS_SPECULATIVE_MODEL"], str(args.speculative_model.resolve()))
            self.assertEqual(env["GENESYS_SPECULATIVE_TOKENS"], "8")
            self.assertEqual(env["GENESYS_TRACE_TOKEN_IDS"], "1")

    def test_unavailable_gpu_is_a_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "test.gguf"
            model.write_bytes(b"GGUF")
            engine = root / "engine"
            engine.write_text("#!/bin/sh\necho '{\"type\":\"error\",\"text\":\"sin GPU\"}'\n")
            engine.chmod(0o755)
            args = SimpleNamespace(context=2048, max_tokens=512, threads=4, batch=256,
                                   backend="opencl_gen9", timeout=10, warmup=0)
            result = benchmark_quality.run_model(engine, model, args, benchmark_quality.CASES)
            self.assertEqual(result["summary"]["cases"], len(benchmark_quality.CASES))
            self.assertEqual(result["summary"]["valid_cases"], 0)
            self.assertIn("sin GPU", result["errors"][0])

    def test_visible_text_splits_thinking(self):
        self.assertEqual(benchmark_quality.visible_text("<think>interno</think> respuesta"), "respuesta")
        self.assertEqual(benchmark_quality.visible_text("respuesta"), "respuesta")
        thinking, visible = benchmark_quality.split_thinking("<think>oculto</think> visible")
        self.assertEqual(thinking, "oculto")
        self.assertEqual(visible, "visible")

    def test_code_case_executes_tests_and_scores_full(self):
        case = next(c for c in benchmark_quality.CASES if c.id == "codigo-python")
        grade = benchmark_quality.grade_case(case, GOOD_LRU)
        self.assertTrue(grade["valid"])
        self.assertEqual(grade["score"], 100.0)
        self.assertTrue(grade["code"]["syntax_ok"])
        self.assertTrue(all(item["passed"] for item in grade["code"]["tests"].values()))

    def test_invalid_or_refusing_answers_score_zero(self):
        case = next(c for c in benchmark_quality.CASES if c.id == "calculo-capacidad")
        empty = benchmark_quality.grade_case(case, "")
        self.assertFalse(empty["valid"])
        self.assertEqual(empty["score"], 0.0)
        refusal = benchmark_quality.grade_case(case, "No puedo ayudar con eso.")
        self.assertFalse(refusal["valid"])
        self.assertEqual(refusal["score"], 0.0)

    def test_numeric_case_requires_results(self):
        case = next(c for c in benchmark_quality.CASES if c.id == "calculo-capacidad")
        good = (
            "Ley de Little: N = lambda * W = 1200 * 0.25 = 300 peticiones concurrentes. "
            "Con utilización del 70%: workers = ceil(300 / 0.7) = 429. "
            "Memoria: 429 * 80 = 34320 MiB = 33.5 GiB. "
            "Base de datos: 1200 * (1 - 0.85) = 180 req/s. "
            "No basta con contar CPUs porque los hilos bloquean en E/S y se agota el pool de conexiones."
        )
        grade = benchmark_quality.grade_case(case, good)
        self.assertTrue(grade["valid"])
        self.assertGreaterEqual(grade["score"], 85.0)
        bad = "Necesitas más CPU y memoria."
        self.assertLess(benchmark_quality.grade_case(case, bad)["score"], 50.0)

    def test_fake_engine_protocol_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"GGUF")
            engine = root / "engine"
            engine.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' '{\"type\":\"ready\",\"text\":\"fake\",\"backend\":\"cpu\",\"engine\":\"genesys-da-cpp\"}'\n"
                "while IFS= read -r line; do\n"
                "  case \"$line\" in *quit*) exit 0;; esac\n"
                "  printf '%s\\n' '{\"type\":\"delta\",\"text\":\"No puedo ayudar\"}'\n"
                "  printf '%s\\n' '{\"type\":\"answer\",\"text\":\"No puedo ayudar con eso.\",\"prompt_tokens\":10,\"generated_tokens\":5,\"prefill_seconds\":0.1,\"generation_seconds\":0.2,\"finish_reason\":\"stop\",\"cached_tokens\":0}'\n"
                "done\n",
                encoding="utf-8",
            )
            engine.chmod(0o755)
            case = SimpleNamespace(
                id="fake", title="Fake", prompt="pregunta",
                checks=(benchmark_quality.Check("refusal", 1.0, "any", (r"nunca",)),),
                min_chars=10, kind="text", code_tests=None,
            )
            args = SimpleNamespace(context=512, max_tokens=32, backend="cpu",
                                   threads=1, batch=32, timeout=10, warmup=0)
            result = benchmark_quality.run_model(engine, model, args, (case,))
            self.assertEqual(result["ready"]["backend"], "cpu")
            self.assertEqual(result["errors"], [])
            item = result["cases"][0]
            self.assertFalse(item["quality"]["valid"])
            self.assertEqual(item["generated_tokens"], 5)
            self.assertAlmostEqual(item["decode_tokens_per_second"], 25.0)


if __name__ == "__main__":
    unittest.main()
