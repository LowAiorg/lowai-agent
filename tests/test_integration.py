"""Run with GENESYS_TEST_BACKEND and GENESYS_TEST_MODEL to exercise real inference."""
import http.server
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
import unittest

BACKEND = os.environ.get('GENESYS_TEST_BACKEND')
MODEL = os.environ.get('GENESYS_TEST_MODEL')
ROOT = Path(__file__).resolve().parents[1]


class ResourceHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        data = ('Una función recibe argumentos y devuelve un resultado. ' * 3).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


@unittest.skipUnless(BACKEND and MODEL, 'Set GENESYS_TEST_BACKEND and GENESYS_TEST_MODEL')
class RealBackendTests(unittest.TestCase):
    def test_learn_before_answer_and_index_project(self):
        server = http.server.HTTPServer(('127.0.0.1', 0), ResourceHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            memory = base / 'memory'
            memory.mkdir()
            project = base / 'project'
            project.mkdir()
            (project / 'hola.py').write_text('def saludo():\n    return "hola"\n')
            (project / 'target').mkdir()
            (project / 'target' / 'ignore.c').write_text('ignored')
            config = json.loads((ROOT / 'memvid-agent-core/config.example.json').read_text())
            config['data_dir'] = str(memory)
            config['model'].update(path=MODEL, name='test', n_ctx=4096, sha256=None, download_url=None)
            config['generation']['max_tokens'] = 12
            config['languages']['installed'] = []
            (base / 'config.json').write_text(json.dumps(config))
            url = f'http://127.0.0.1:{server.server_port}/guide'
            catalog = [{'key': name, 'name': name.title(), 'resources': [{'title': 'Guía', 'url': url}]} for name in ('c', 'python')]
            (memory / 'languages_catalog.json').write_text(json.dumps(catalog))
            env = dict(os.environ, GENESYS_HOME=str(base), ATEN_THREADS='4')
            proc = subprocess.Popen([BACKEND], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
            def cleanup_process():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    stream.close()
            self.addCleanup(cleanup_process)
            lines = queue.Queue()
            threading.Thread(target=lambda: [lines.put(line) for line in proc.stdout], daemon=True).start()

            def wait_for(kind):
                events = []
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    try:
                        line = lines.get(timeout=max(0, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if not line:
                        self.fail('Backend ended before ' + kind)
                    event = json.loads(line)
                    events.append(event)
                    if event['type'] == kind:
                        return events
                self.fail('Timeout waiting for ' + kind)

            wait_for('ready')
            proc.stdin.write(json.dumps({'action': 'chat', 'text': 'Hazme algo en c', 'history': []}) + '\n')
            proc.stdin.flush()
            events = wait_for('answer')
            texts = [e['text'] for e in events]
            self.assertLess(next(i for i, t in enumerate(texts) if t.startswith('c:')), texts.index('Pensando…'))
            self.assertTrue(list((memory / 'knowledge').glob('*.mv2')), 'Knowledge must be flushed before answering')
            self.assertTrue(list((memory / 'conversations').glob('*.mv2')), 'Conversation must be flushed before answering')
            previous = [{'role': 'user', 'text': 'Hazme algo en c'},
                        {'role': 'assistant', 'text': events[-1]['text']}]
            proc.stdin.write(json.dumps({'action': 'chat', 'text': 'Continúa brevemente', 'history': previous}) + '\n')
            proc.stdin.flush()
            wait_for('answer')
            self.assertEqual(len(list((memory / 'conversations').glob('*.mv2'))), 2)
            proc.stdin.write(json.dumps({'action': 'project', 'path': str(project)}) + '\n')
            proc.stdin.flush()
            events = wait_for('done')
            self.assertTrue(any('python:' in e['text'] for e in events))
            self.assertIn('1 archivos', events[-1]['text'])
            proc.stdin.write('{"action":"quit"}\n')
            proc.stdin.flush()
            self.assertEqual(proc.wait(timeout=20), 0)
            reopened = subprocess.run([BACKEND], input='{"action":"quit"}\n', capture_output=True,
                                      text=True, env=env, timeout=90, check=True)
            events = [json.loads(line) for line in reopened.stdout.splitlines()]
            legacy = next(event['messages'] for event in events if event['type'] == 'legacy_history')
            self.assertTrue(any(message['text'] == 'Hazme algo en c' for message in legacy))
            self.assertTrue(any(message['text'] == 'Continúa brevemente' for message in legacy))


if __name__ == '__main__':
    unittest.main()
