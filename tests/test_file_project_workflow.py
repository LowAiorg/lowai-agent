"""End-to-end checks for creating/opening files and reading code projects.

These exercise the same functions the GTK application calls, without needing a
display, a GGUF model or network. They cover the deterministic tool layer
(fs.*) and the agent loop that the model drives.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_loop
import system_tools as tools


def scripted(responses):
    calls = []

    def plan(system, prompt):
        calls.append((system, prompt))
        return responses.pop(0)

    return plan, calls


class FileProjectWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='genesys-da-files-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'src').mkdir()
        (self.root / 'src/app.py').write_text(
            "def saludo():\n    return 'hola'\n", encoding='utf-8')
        (self.root / 'README.md').write_text('# demo\n', encoding='utf-8')
        (self.root / '.env').write_text('TOKEN=secreto\n', encoding='utf-8')
        (self.root / 'target').mkdir()
        (self.root / 'target/ignored.c').write_text('int x;', encoding='utf-8')
        (self.root / 'bin.dat').write_bytes(b'\x00\x01\x02')
        self.outside = self.root.parent / f'{self.root.name}-outside.txt'
        self.outside.write_text('fuera', encoding='utf-8')
        self.addCleanup(lambda: self.outside.unlink(missing_ok=True))

    def execute(self, name, args, project):
        return tools.execute(name, args, project=project)

    def test_reads_and_searches_a_code_project(self):
        listing = tools.list_project(self.root, '.')
        self.assertTrue(listing.ok)
        self.assertIn('dir\tsrc', listing.text)
        self.assertIn('app.py', tools.list_project(self.root, 'src').text)
        self.assertIn('src/app.py', tools.glob_project(self.root, 'src/*.py').text)
        grep = tools.grep_project(self.root, 'def saludo')
        self.assertTrue(grep.ok)
        self.assertIn('src/app.py:1', grep.text)
        self.assertIn('(sin coincidencias)', tools.grep_project(self.root, 'int x').text)
        read = tools.read_project_file(self.root, 'src/app.py')
        self.assertTrue(read.ok)
        self.assertIn('def saludo()', read.text)
        self.assertIn('   1  def', read.text)

    def test_creates_edits_reads_and_opens_a_file(self):
        created = tools.write_project_file(self.root, 'src/nuevo.py', "print('uno')\n")
        self.assertTrue(created.ok)
        self.assertEqual((self.root / 'src/nuevo.py').read_text(), "print('uno')\n")
        self.assertTrue(tools.write_project_file(self.root, 'src/nuevo.py', "print('dos')\n").ok)
        self.assertTrue(tools.edit_project_file(self.root, 'src/nuevo.py', 'dos', 'tres').ok)
        self.assertIn('tres', tools.read_project_file(self.root, 'src/nuevo.py').text)
        self.assertIn('Crear src/preview.txt',
                      tools.preview('fs.write', {'path': 'src/preview.txt', 'content': 'abc'}, self.root))

        captured = []

        class FakePopen:
            def __init__(self, argv, **kwargs):
                captured.append(argv)

        with patch.object(tools.subprocess, 'Popen', FakePopen):
            opened = tools.open_project_path(self.root, 'src/nuevo.py')
        self.assertTrue(opened.ok)
        self.assertEqual(captured, [['xdg-open', str((self.root / 'src/nuevo.py').resolve())]])

    def test_deterministic_intents_execute_without_agent_loop(self):
        path, content = tools.write_request('crea el archivo src/notas.txt con el texto hola')
        self.assertEqual((path, content), ('src/notas.txt', 'hola'))
        self.assertTrue(tools.execute('fs.write', {'path': path, 'content': content}, self.root).ok)
        self.assertEqual((self.root / 'src/notas.txt').read_text(), 'hola')
        folder = tools.list_request('lista los archivos de la carpeta src')
        self.assertEqual(folder, 'src')
        self.assertIn('app.py', tools.execute('fs.list', {'path': folder}, self.root).text)
        pattern, where = tools.grep_request('busca def saludo en los archivos del proyecto')
        self.assertEqual((pattern, where), ('def saludo', '.'))
        self.assertIn('src/app.py:1',
                      tools.execute('fs.grep', {'pattern': pattern, 'path': where}, self.root).text)

    def test_confines_writes_and_reads_to_the_project(self):
        self.assertFalse(tools.write_project_file(self.root, '../outside.txt', 'x').ok)
        self.assertFalse(tools.write_project_file(self.root, '/tmp/outside.txt', 'x').ok)
        self.assertFalse(tools.read_project_file(self.root, '.env').ok)
        self.assertFalse(tools.read_project_file(self.root, 'bin.dat').ok)
        (self.root / 'enlace.txt').symlink_to(self.outside)
        self.assertFalse(tools.read_project_file(self.root, 'enlace.txt').ok)
        self.assertFalse(tools.write_project_file(
            self.root, 'grande.txt', 'x' * (tools.MAX_WRITE_BYTES + 1)).ok)

    def test_agent_loop_lists_creates_reads_and_opens(self):
        executed = []
        opened = []

        def execute(name, args, project):
            executed.append(name)
            return self.execute_tool(name, args, project, opened)

        responses = [
            '{"tool":"fs.list","args":{"path":"."}}',
            '{"tool":"fs.write","args":{"path":"src/agente.py","content":"print(42)\\n"}}',
            '{"tool":"fs.read","args":{"path":"src/agente.py"}}',
            '{"tool":"fs.open","args":{"path":"src/agente.py"}}',
            '{"final":"Creado, leído y abierto"}',
        ]
        outcome = agent_loop.run(
            'lista los archivos y después crea src/agente.py, léelo y abre el archivo src/agente.py',
            lambda system, prompt: responses.pop(0), execute,
            confirm=lambda *args: True, select_project=lambda: str(self.root),
            project=self.root, max_steps=6,
        )
        self.assertEqual(outcome, ('answer', 'Creado, leído y abierto'))
        self.assertEqual(executed, ['fs.list', 'fs.write', 'fs.read', 'fs.open'])
        self.assertEqual((self.root / 'src/agente.py').read_text(), 'print(42)\n')
        self.assertEqual(opened, [str((self.root / 'src/agente.py').resolve())])

    def execute_tool(self, name, args, project, opened):
        class FakePopen:
            def __init__(self, argv, **kwargs):
                opened.append(argv[1])

        with patch.object(tools.subprocess, 'Popen', FakePopen):
            return tools.execute(name, args, project=project,
                                 cancel=self.cancel_event())

    def cancel_event(self):
        import threading
        return threading.Event()

    def test_denied_confirmation_does_not_write(self):
        responses = [
            '{"tool":"fs.write","args":{"path":"src/denegado.py","content":"x"}}',
            '{"final":"cancelado"}',
        ]
        outcome = agent_loop.run(
            'crea src/denegado.py', lambda system, prompt: responses.pop(0),
            self.execute, confirm=lambda *args: False,
            select_project=lambda: str(self.root), project=self.root,
        )
        self.assertEqual(outcome, ('answer', 'cancelado'))
        self.assertFalse((self.root / 'src/denegado.py').exists())

    def test_asks_for_a_project_when_none_is_selected(self):
        responses = ['{"tool":"fs.list","args":{"path":"."}}', '{"final":"ok"}']
        selected = []

        def select():
            selected.append(True)
            return str(self.root)

        outcome = agent_loop.run(
            'lista los archivos', lambda system, prompt: responses.pop(0),
            self.execute, confirm=lambda *args: True, select_project=select,
        )
        self.assertEqual(outcome[0], 'answer')
        self.assertEqual(selected, [True])


if __name__ == '__main__':
    unittest.main()
