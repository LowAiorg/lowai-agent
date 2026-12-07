import threading
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_loop
import system_tools


def scripted(responses):
    calls = []

    def plan(system, prompt):
        calls.append((system, prompt))
        if not responses:
            raise AssertionError('plan llamado demasiadas veces')
        return responses.pop(0)

    return plan, calls


class AgentLoopTests(unittest.TestCase):
    def test_executes_a_tool_and_returns_the_final_answer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.txt').write_text('hola', encoding='utf-8')
            executed = []

            def execute(name, args, project):
                executed.append((name, args))
                return system_tools.execute(name, args, project=project)

            plan, calls = scripted([
                '{"tool":"fs.read","args":{"path":"a.txt"}}',
                '{"final":"He leído hola"}',
            ])
            outcome = agent_loop.run('lee el archivo a.txt y resúmelo', plan, execute,
                                     confirm=lambda *args: True,
                                     select_project=lambda: d, project=d)
            self.assertEqual(outcome, ('answer', 'He leído hola'))
            self.assertEqual(executed, [('fs.read', {'path': 'a.txt'})])
            self.assertIn('hola', calls[1][1])

    def test_invalid_json_gets_one_repair_attempt(self):
        plan, calls = scripted(['no es json', '{"final":"ok"}'])
        outcome = agent_loop.run('responde', plan, lambda *args: None,
                                 confirm=lambda *args: True,
                                 select_project=lambda: None)
        self.assertEqual(outcome, ('answer', 'ok'))
        self.assertEqual(len(calls), 2)

    def test_denied_confirmation_skips_execution(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            executed = []

            def execute(name, args, project):
                executed.append(name)
                return system_tools.ToolResult(name, 'ok', 'ok')

            plan, _ = scripted([
                '{"tool":"fs.write","args":{"path":"nuevo.txt","content":"x"}}',
                '{"final":"No se escribió nada"}',
            ])
            outcome = agent_loop.run('crea un archivo nuevo.txt', plan, execute,
                                     confirm=lambda *args: False,
                                     select_project=lambda: d, project=d)
            self.assertEqual(outcome, ('answer', 'No se escribió nada'))
            self.assertEqual(executed, [])

    def test_unknown_tool_is_reported_to_the_next_step(self):
        plan, calls = scripted([
            '{"tool":"fs.nope","args":{}}',
            '{"final":"No existe"}',
        ])
        outcome = agent_loop.run('lee un archivo', plan, lambda *args: None,
                                 confirm=lambda *args: True,
                                 select_project=lambda: None)
        self.assertEqual(outcome, ('answer', 'No existe'))
        self.assertIn('no disponible', calls[1][1])

    def test_project_is_selected_when_a_tool_needs_one(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.txt').write_text('x', encoding='utf-8')
            selected = []

            def select():
                selected.append(True)
                return d

            plan, _ = scripted([
                '{"tool":"fs.list","args":{"path":"."}}',
                '{"final":"Hay a.txt"}',
            ])
            outcome = agent_loop.run('lista los archivos y resúmelos', plan,
                                     lambda name, args, project: system_tools.execute(name, args, project=project),
                                     confirm=lambda *args: True,
                                     select_project=select)
            self.assertEqual(outcome, ('answer', 'Hay a.txt'))
            self.assertEqual(len(selected), 1)

    def test_task_delegates_to_a_bounded_subtask(self):
        plan, _ = scripted([
            '{"tool":"task","args":{"prompt":"responde hola"}}',
            '{"final":"sub ok"}',
        ])
        outcome = agent_loop.run('delega una subtarea', plan, lambda *args: None,
                                 confirm=lambda *args: True,
                                 select_project=lambda: None)
        self.assertEqual(outcome, ('answer', 'sub ok'))

    def test_task_propagates_subtask_error(self):
        plan, _ = scripted([
            '{"tool":"task","args":{"prompt":"falla"}}',
            'no es json',
            'tampoco es json',
        ])
        outcome = agent_loop.run('delega una subtarea que falla', plan,
                                 lambda *args: None,
                                 confirm=lambda *args: True,
                                 select_project=lambda: None)
        self.assertEqual(outcome[0], 'error')
        self.assertIn('JSON', outcome[1])

    def test_cancel_before_starting(self):
        cancel = threading.Event()
        cancel.set()
        plan, calls = scripted(['{"final":"no"}'])
        outcome = agent_loop.run('hola', plan, lambda *args: None,
                                 confirm=lambda *args: True,
                                 select_project=lambda: None, cancel=cancel)
        self.assertEqual(outcome, ('cancelled', 'Agente cancelado.'))
        self.assertEqual(calls, [])

    def test_sandbox_tool_from_agent_loop(self):
        import shutil
        if not system_tools.sandbox_supported():
            self.skipTest('bubblewrap/namespaces de usuario no disponibles')
        plan, _ = scripted([
            '{"tool":"sandbox.run","args":{"code":"print(6 * 7)"}}',
            '{"final":"42"}',
        ])
        outcome = agent_loop.run('prueba este código en el sandbox', plan,
                                 lambda name, args, project: system_tools.execute(name, args),
                                 confirm=lambda *args: True,
                                 select_project=lambda: None)
        self.assertEqual(outcome[0], 'answer')
        self.assertIn('42', outcome[1])

    def test_recent_context_is_included_in_the_prompt(self):
        prompt = agent_loop.user_prompt('prueba el código', 'proj', [], 'CONTEXTO-UNICO')
        self.assertIn('CONTEXTO-UNICO', prompt)

    def test_parse_action_accepts_markdown_fences(self):
        action = agent_loop.parse_action('```json\n{"final":"ok"}\n```')
        self.assertEqual(action, {'final': 'ok'})
        self.assertEqual(agent_loop.parse_action('{"tool": "fs.read"}'),
                         {'tool': 'fs.read', 'args': {}})
        self.assertEqual(agent_loop.parse_action('{"tool":"fs.read","args":{"path":"a"}}'),
                         {'tool': 'fs.read', 'args': {'path': 'a'}})


if __name__ == '__main__':
    unittest.main()
