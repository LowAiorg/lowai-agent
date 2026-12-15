import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import system_tools as tools


class ToolTests(unittest.TestCase):
    def test_routes_specific_system_questions_without_false_weather_match(self):
        self.assertEqual(tools.identify('¿Qué temperatura tiene mi ordenador?'), 'temperature')
        self.assertEqual(tools.identify('¿Cuánta memoria RAM tengo disponible?'), 'memory')
        self.assertEqual(tools.identify('¿Cuánto espacio libre hay en mi disco?'), 'disk')
        self.assertEqual(tools.identify('¿Qué procesador tengo?'), 'cpu')
        self.assertEqual(tools.identify('Ejecuta las pruebas del proyecto'), 'project_tests')
        self.assertEqual(tools.identify('¿Cuál es mi IP local?'), 'network')
        self.assertEqual(tools.identify('dime mi red wifi'), 'network')
        self.assertEqual(tools.identify('¿Qué herramientas tienes?'), 'help')
        self.assertEqual(tools.identify('ayuda'), 'help')
        self.assertIsNone(tools.identify('¿Qué temperatura hará mañana en Madrid?'))
        self.assertIsNone(tools.identify('Escribe una función de Python'))
        self.assertIsNone(tools.identify('la red neuronal'))

    def test_routing_survives_common_typos_and_bare_temperature(self):
        self.assertEqual(tools.identify('puedes decirme la temperratura de mi ordenador?'), 'temperature')
        self.assertEqual(tools.identify('puedes decirme la temepratura del ordenador'), 'temperature')
        self.assertEqual(tools.identify('dime la temperatura'), 'temperature')
        self.assertEqual(tools.identify('¿Cuanta memori RAM tengo?'), 'memory')
        self.assertEqual(tools.identify('quanto espaco libre hay en el disco?'), 'disk')
        self.assertEqual(tools.identify('que prosesador tengo?'), 'cpu')

    def test_temperature_uses_real_fixture_and_rejects_bad_sensors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hw = root / 'class/hwmon/hwmon0'
            hw.mkdir(parents=True)
            (hw / 'name').write_text('coretemp')
            (hw / 'temp1_label').write_text('Package id 0')
            (hw / 'temp1_input').write_text('42500')
            (hw / 'temp2_input').write_text('not a number')
            (hw / 'temp3_input').write_text('999999999')
            result = tools.temperatures(root)
            self.assertTrue(result.ok)
            self.assertIn('42.5 °C', result.text)
            self.assertIn('Package id 0', result.text)
            self.assertNotIn('999999', result.text)

    def test_temperature_no_data_is_an_explicit_failure(self):
        with tempfile.TemporaryDirectory() as d:
            result = tools.temperatures(Path(d))
            self.assertFalse(result.ok)
            self.assertIn('No encuentro sensores', result.text)

    def test_temperature_falls_back_to_thermal_zones(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            zone = root / 'class/thermal/thermal_zone0'
            zone.mkdir(parents=True)
            (zone / 'type').write_text('test_cpu')
            (zone / 'temp').write_text('51000')
            self.assertIn('51.0 °C', tools.temperatures(root).text)

    def test_memory_calculation_and_missing_values(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'meminfo').write_text('MemTotal: 1048576 kB\nMemAvailable: 524288 kB\n')
            result = tools.memory(root)
            self.assertTrue(result.ok)
            self.assertIn('50 %', result.text)
            (root / 'meminfo').write_text('MemTotal: 1 kB\n')
            self.assertFalse(tools.memory(root).ok)

    def test_cpu_sample_excludes_guest_and_handles_malformed_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'stat').write_text('cpu 10 2 3 40 5 1 1 0 7 8\n')
            self.assertEqual(tools._cpu_sample(root), (62, 45))
            (root / 'stat').write_text('cpu invalid\n')
            self.assertIsNone(tools._cpu_sample(root))

    def test_disk_unavailable_and_unknown_tool(self):
        with patch.object(tools.os, 'statvfs', side_effect=OSError('sin acceso')):
            self.assertFalse(tools.disk('/does-not-exist').ok)
        self.assertFalse(tools.run('unknown').ok)

    def test_project_file_operations_and_preview(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'src').mkdir()
            (root / 'src/a.py').write_text('uno\ndos\n', encoding='utf-8')
            listing = tools.list_project(root)
            self.assertTrue(listing.ok)
            self.assertIn('src', listing.text)
            self.assertIn('src/a.py', tools.glob_project(root, 'src/*.py').text)
            self.assertIn('src/a.py:2', tools.grep_project(root, 'dos').text)
            self.assertTrue(tools.read_project_file(root, str(root / 'src/a.py')).ok)
            self.assertTrue(tools.write_project_file(root, 'src/b.txt', 'hola').ok)
            self.assertEqual((root / 'src/b.txt').read_text(), 'hola')
            self.assertTrue(tools.edit_project_file(root, 'src/b.txt', 'hola', 'adios').ok)
            self.assertEqual((root / 'src/b.txt').read_text(), 'adios')
            self.assertIn('+bye', tools.preview('fs.edit',
                                                {'path': 'src/b.txt', 'old': 'adios', 'new': 'bye'}, root))
            self.assertTrue(tools.delete_project_file(root, 'src/b.txt').ok)
            self.assertFalse((root / 'src/b.txt').exists())
            self.assertFalse(tools.write_project_file(root, '../outside.txt', 'x').ok)
            self.assertFalse(tools.write_project_file(root, '/tmp/outside.txt', 'x').ok)
            (root / 'multi.txt').write_text('a a', encoding='utf-8')
            self.assertFalse(tools.edit_project_file(root, 'multi.txt', 'a', 'b').ok)

    def test_shell_runner_uses_argv_and_rejects_shell_syntax(self):
        with tempfile.TemporaryDirectory() as d:
            result = tools.run_command(d, f'{sys.executable} -c "print(123)"')
            self.assertTrue(result.ok)
            self.assertIn('123', result.text)
            self.assertFalse(tools.run_command(d, 'echo x | cat').ok)
            self.assertFalse(tools.run_command(d, 'echo x > out').ok)

    def test_todo_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn('sin tareas', tools.todo_read(d).text)
            self.assertTrue(tools.todo_write(d, ['uno', 'dos']).ok)
            self.assertIn('2. dos', tools.todo_read(d).text)

    def test_git_read_requests_are_deterministic(self):
        self.assertEqual(tools.git_request('git status'), 'git.status')
        self.assertEqual(tools.git_request('muéstrame el estado del repositorio'), 'git.status')
        self.assertEqual(tools.git_request('git diff'), 'git.diff')
        self.assertEqual(tools.git_request('git log'), 'git.log')
        self.assertEqual(tools.git_request('qué rama de git tengo'), 'git.branch')
        self.assertIsNone(tools.git_request('haz un commit'))
        self.assertIsNone(tools.git_request('estado del sistema'))

    def test_git_and_script_tools_are_offered(self):
        self.assertIn('git.status', tools.tools_for('git status'))
        self.assertIn('git.commit', tools.tools_for('haz un commit con los cambios'))
        self.assertIn('git.push', tools.tools_for('sube los cambios con git push'))
        self.assertIn('script.save', tools.tools_for('descarga el script que has creado'))
        self.assertIn('script.save', tools.tools_for('hazme un script de python'))

    def test_map_request_extracts_places_and_rejects_tools(self):
        self.assertEqual(tools.map_request('enséñame Madrid'), 'Madrid')
        self.assertEqual(tools.map_request('muéstrame el mapa de París'), 'París')
        self.assertEqual(tools.map_request('¿Dónde está Roma?'), 'Roma')
        self.assertEqual(tools.map_request('cómo llegar a Barcelona'), 'Barcelona')
        self.assertEqual(tools.map_request('Madrid en el mapa'), 'Madrid')
        self.assertEqual(tools.map_request('enséñame Madrid en Google Maps'), 'Madrid')
        self.assertIsNone(tools.map_request('enséñame el archivo a.txt'))
        self.assertIsNone(tools.map_request('muéstrame la temperatura'))
        self.assertIsNone(tools.map_request('enséñame un mapa'))
        self.assertIsNone(tools.map_request('abre la terminal'))
        self.assertIsNone(tools.map_request('muéstrame las noticias'))
        self.assertIsNone(tools.map_request('ver la película'))
        self.assertIsNone(tools.map_request('abre la calculadora'))

    def test_time_routing_and_open_requests(self):
        self.assertEqual(tools.identify('¿Qué hora es?'), 'datetime')
        self.assertTrue(tools.datetime_info().ok)
        self.assertEqual(tools.open_request('abre el archivo README.md con la aplicación'),
                         'README.md')
        self.assertIsNone(tools.open_request('abre el archivo README.md'))
        self.assertIn('fs.open', tools.tools_for('abre README.md en el editor'))
        self.assertIn('web.download', tools.tools_for('descarga https://example.com/programa'))
        self.assertEqual(tools.host_query('hora y temperatura del equipo'),
                         ['temperature', 'datetime'])

    def test_deterministic_file_intents(self):
        self.assertEqual(tools.write_request('crea el archivo notas.txt con el texto hola'),
                         ('notas.txt', 'hola'))
        self.assertEqual(tools.write_request('crea el archivo src/nuevo.py que contenga print(1)'),
                         ('src/nuevo.py', 'print(1)'))
        self.assertEqual(tools.write_request('escribe en el archivo notas.txt: hola mundo'),
                         ('notas.txt', 'hola mundo'))
        self.assertEqual(tools.write_request('guarda el texto hola en notas.txt'),
                         ('notas.txt', 'hola'))
        self.assertIsNone(tools.write_request('escribe una función en Python'))
        self.assertIsNone(tools.write_request('crea un archivo con el texto hola'))
        self.assertIsNone(tools.write_request('abre el archivo notas.txt con el editor'))
        self.assertEqual(tools.list_request('lista los archivos de la carpeta src'), 'src')
        self.assertEqual(tools.list_request('muéstrame la carpeta src'), 'src')
        self.assertEqual(tools.list_request('qué hay en src'), 'src')
        self.assertEqual(tools.list_request('lista los archivos del proyecto'), '.')
        self.assertIsNone(tools.list_request('muéstrame el contenido de a.txt'))
        self.assertIsNone(tools.list_request('lista los archivos y después crea x.txt'))
        self.assertEqual(tools.grep_request('busca def saludo en los archivos del proyecto'),
                         ('def saludo', '.'))
        self.assertEqual(tools.grep_request("busca 'TODO' en la carpeta src"), ('TODO', 'src'))
        self.assertIsNone(tools.grep_request('busca en internet python'))

    def test_folder_analysis_requests(self):
        self.assertEqual(tools.folder_request('analiza /home/x/Documentos'),
                         ('/home/x/Documentos', 'analyze'))
        self.assertEqual(tools.folder_request('analiza /home/x/Documentos dime cuantos archivos hay'),
                         ('/home/x/Documentos', 'count'))
        self.assertEqual(tools.folder_request('ejecuta /home/x/Documentos dime cuantos archivos hay'),
                         ('/home/x/Documentos', 'count'))
        self.assertEqual(tools.folder_request('cuántos archivos hay en /home/x/Documentos'),
                         ('/home/x/Documentos', 'count'))
        self.assertEqual(tools.folder_request('analiza la carpeta src'), ('src', 'analyze'))
        self.assertEqual(tools.folder_request('cuántos archivos hay en el proyecto'),
                         (None, 'count'))
        self.assertIsNone(tools.folder_request('escribe un script que cuente archivos'))
        self.assertIsNone(tools.folder_request('analiza el código'))

    def test_analyze_path_counts_and_ignores_build_trees(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'src').mkdir()
            (root / 'src/a.py').write_text('x' * 10, encoding='utf-8')
            (root / 'src/b.txt').write_text('y' * 5, encoding='utf-8')
            (root / 'target').mkdir()
            (root / 'target/ignored.c').write_text('z', encoding='utf-8')
            (root / '.hidden').write_text('h', encoding='utf-8')
            counted = tools.analyze_path(root, allowed_root=root, mode='count')
            self.assertTrue(counted.ok)
            self.assertIn('Archivos: 2', counted.text)
            self.assertIn('Carpetas: 1', counted.text)
            self.assertIn('15 B', counted.text)
            summary = tools.analyze_path(root, allowed_root=root, mode='analyze')
            self.assertTrue(summary.ok)
            self.assertIn(f'Carpeta: {root.resolve()}', summary.text)
            self.assertIn('py (1)', summary.text)
            self.assertIn('txt (1)', summary.text)
            self.assertFalse(tools.analyze_path('/etc', mode='count').ok)

    def test_download_url_local_server(self):
        import http.server
        import threading
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'#!/bin/sh\necho hola\n'
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *_):
                pass
        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(Path, 'home', return_value=Path(d)):
                result = tools.download_url(f'http://127.0.0.1:{server.server_port}/programa.sh',
                                            'programa.sh')
            self.assertTrue(result.ok)
            saved = Path(d) / 'Downloads' / 'programa.sh'
            self.assertEqual(saved.read_text(), '#!/bin/sh\necho hola\n')
            self.assertIn('programa.sh', result.text)

    def test_open_project_path_uses_xdg_open(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.txt').write_text('hola', encoding='utf-8')
            with patch.object(tools.subprocess, 'Popen') as popen:
                result = tools.open_project_path(root, 'a.txt')
            self.assertTrue(result.ok)
            self.assertEqual(popen.call_args.args[0][0], 'xdg-open')
            self.assertFalse(tools.open_project_path(root, '../fuera.txt').ok)

    def test_multiple_host_intents_are_detected(self):
        self.assertEqual(tools.host_tools('temperatura y memoria del equipo'),
                         ['temperature', 'memory'])
        self.assertEqual(tools.host_query('temperatura y memoria del equipo'),
                         ['temperature', 'memory'])
        self.assertEqual(tools.host_query('temperatura y memoria del archivo'), [])
        self.assertEqual(tools.host_query('temperatura'), [])

    def test_agent_tool_selection_and_intent(self):
        self.assertIn('fs.write', tools.tools_for('crea un archivo'))
        self.assertIn('shell.run', tools.tools_for('ejecuta cargo test'))
        self.assertIn('web.fetch', tools.tools_for('descarga https://example.com'))
        self.assertIn('sandbox.run', tools.tools_for('prueba este código en el sandbox'))
        self.assertTrue(tools.needs_agent('lista los archivos del proyecto'))
        self.assertTrue(tools.needs_agent('ejecuta ls -la'))
        self.assertFalse(tools.needs_agent('hola, ¿cómo estás?'))
        self.assertFalse(tools.needs_agent('escribe una función en Python'))

    def test_coding_request_detection(self):
        self.assertTrue(tools.is_coding_request('haz una función en Python que calcule la edad'))
        self.assertTrue(tools.is_coding_request('escribe un programa en Rust'))
        self.assertTrue(tools.is_coding_request(
            'puedes hacer una funcion en python que me pregunte mi fecha de nacimiento '
            'y me diga los años que tengo??'))
        self.assertTrue(tools.is_coding_request('necesito un programa en C'))
        self.assertFalse(tools.is_coding_request('¿qué es Python?'))
        self.assertFalse(tools.is_coding_request('¿puedes explicarme Python?'))
        self.assertFalse(tools.is_coding_request('crea un archivo de notas'))


    def test_script_save_and_download(self):
        self.assertEqual(tools.script_extension('python'), 'py')
        self.assertEqual(tools.script_extension('', '#!/bin/bash\necho hola'), 'sh')
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'run.py'
            result = tools.save_script(target, 'print(1)', 'python')
            self.assertTrue(result.ok)
            self.assertEqual(target.read_text(encoding='utf-8'), 'print(1)')
            self.assertEqual(target.stat().st_mode & 0o777, 0o644)
            downloaded = tools.save_script_download(
                '#!/bin/sh\necho hola', language='bash', directory=Path(d) / 'Downloads')
            self.assertTrue(downloaded.ok)
            files = list((Path(d) / 'Downloads').glob('genesys-da-script-*.sh'))
            self.assertEqual(len(files), 1)
            self.assertIn('echo hola', files[0].read_text(encoding='utf-8'))

    def test_git_tools_in_temporary_repository(self):
        self.assertEqual(tools._git_env()['GIT_TERMINAL_PROMPT'], '0')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
            subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=root, check=True)
            subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
            (root / 'a.txt').write_text('hola', encoding='utf-8')
            status = tools.git_status(root)
            self.assertTrue(status.ok)
            self.assertIn('a.txt', status.text)
            self.assertTrue(tools.git_add(root, 'a.txt').ok)
            commit = tools.git_commit(root, 'primer commit')
            self.assertTrue(commit.ok)
            self.assertIn('primer commit', tools.git_log(root).text)
            self.assertTrue(tools.git_branch(root).ok)
            self.assertTrue(tools.git_diff(root).ok)
            self.assertTrue(tools.execute('git.status', project=root).ok)
            self.assertFalse(tools.git_add(root, '../fuera.txt').ok)

    def test_sandbox_request_extraction(self):
        self.assertEqual(tools.sandbox_request(
            'ejecuta en el sandbox este código Python: print(5+5)'), 'print(5+5)')
        self.assertEqual(tools.sandbox_request(
            'prueba este código en el sandbox:\n```python\nprint(1)\n```'), 'print(1)')
        self.assertIsNone(tools.sandbox_request('hola, ¿qué tal?'))

    def test_sandbox_runs_python_without_home_or_network(self):
        import shutil
        if not tools.sandbox_supported():
            self.skipTest('bubblewrap/namespaces de usuario no disponibles')
        code = ('import os, socket\n'
                'print("home", os.listdir("/home"))\n'
                'try:\n'
                ' socket.create_connection(("1.1.1.1", 80), timeout=1)\n'
                ' print("NET")\n'
                'except Exception:\n'
                ' print("sin red")\n')
        result = tools.sandbox_run(code)
        self.assertTrue(result.ok)
        self.assertIn('home []', result.text)
        self.assertIn('sin red', result.text)

    def test_sandbox_hides_session_environment(self):
        if not tools.sandbox_supported():
            self.skipTest('bubblewrap/namespaces de usuario no disponibles')
        code = ('import os\n'
                'print("env", sorted(k for k in os.environ if k in '
                '("DBUS_SESSION_BUS_ADDRESS", "SSH_AUTH_SOCK", "XDG_RUNTIME_DIR", "DISPLAY")))\n'
                'print("run_user", os.path.exists("/run/user"))\n'
                'print("home", os.environ.get("HOME"))\n')
        result = tools.sandbox_run(code)
        self.assertTrue(result.ok)
        self.assertIn('env []', result.text)
        self.assertIn('run_user False', result.text)
        self.assertIn('home /tmp', result.text)

    def test_sandbox_execute_tool(self):
        import shutil
        if not tools.sandbox_supported():
            self.skipTest('bubblewrap/namespaces de usuario no disponibles')
        result = tools.execute('sandbox.run', {'code': 'print(6 * 7)'})
        self.assertTrue(result.ok)
        self.assertIn('42', result.text)

    def test_execute_dispatches_project_and_host_tools(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.txt').write_text('hola', encoding='utf-8')
            self.assertTrue(tools.execute('fs.read', {'path': 'a.txt'}, project=root).ok)
            self.assertTrue(tools.execute('host.memory').ok)
            self.assertFalse(tools.execute('fs.nope', {}, project=root).ok)

    def test_web_fetch_local_server(self):
        import http.server
        import threading

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'<html><body><h1>Hola</h1></body></html>'
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        result = tools.fetch_url(f'http://127.0.0.1:{server.server_port}/')
        self.assertTrue(result.ok)
        self.assertIn('Hola', result.text)

    def test_local_read_only_tools(self):
        self.assertTrue(tools.memory().ok)
        self.assertTrue(tools.disk().ok)
        self.assertTrue(tools.cpu().ok)
        self.assertTrue(tools.system().ok)
        self.assertTrue(tools.network().ok)
        self.assertTrue(tools.run('help').ok)

    def test_network_reads_local_addresses_and_default_route(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'proc/net').mkdir(parents=True)
            (root / 'proc/net/route').write_text(
                'Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n'
                'eth0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n')
            eth = root / 'sys/class/net/eth0'
            eth.mkdir(parents=True)
            (eth / 'address').write_text('aa:bb:cc:dd:ee:ff')
            (eth / 'operstate').write_text('up')
            with patch.object(tools.socket, 'gethostname', return_value='genesys-da-test'), \
                    patch.object(tools.socket, 'getaddrinfo',
                                 return_value=[(2, 1, 6, '', ('192.168.1.50', 0))]), \
                    patch.object(tools.socket, 'socket', side_effect=OSError('sin udp')):
                result = tools.network(root / 'proc', root / 'sys')
            self.assertTrue(result.ok)
            self.assertIn('192.168.1.50', result.text)
            self.assertIn('192.168.1.1', result.text)
            self.assertIn('eth0', result.text)
            self.assertIn('aa:bb:cc:dd:ee:ff', result.text)

    def test_network_no_data_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(tools.socket, 'getaddrinfo', side_effect=OSError('sin dns')), \
                    patch.object(tools.socket, 'socket', side_effect=OSError('sin udp')):
                result = tools.network(root / 'proc', root / 'sys')
            self.assertFalse(result.ok)
            self.assertIn('No puedo leer', result.text)

    def test_project_runner_selects_fixed_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'tests').mkdir()
            command = tools.project_test_command(root, 'ejecuta las pruebas de Python')
            self.assertEqual(command[1:], ['-m', 'unittest', 'discover'])
            with self.assertRaises(ValueError):
                tools.project_test_command(root, 'ejecuta las pruebas de Rust')

    def test_project_runner_captures_success_failure_and_limits_output(self):
        with tempfile.TemporaryDirectory() as d:
            stop = threading.Event()
            ok = tools.run_project_tests([sys.executable, '-c', 'print("pasó")'], d, stop)
            self.assertTrue(ok.ok)
            self.assertIn('Código de salida: 0', ok.text)
            self.assertIn('pasó', ok.text)
            bad = tools.run_project_tests([sys.executable, '-c', 'import sys; sys.exit(7)'], d, stop)
            self.assertFalse(bad.ok)
            self.assertIn('Código de salida: 7', bad.text)
            large = tools.run_project_tests([sys.executable, '-c', 'print("x" * 10000)'], d, stop, max_output=100)
            self.assertTrue(large.ok)
            self.assertIn('salida truncada', large.text)
            self.assertLess(len(large.text), 500)

    def test_project_file_request_only_routes_explicit_reads(self):
        self.assertEqual(tools.project_file_request('lee el archivo src/main.py'), 'src/main.py')
        self.assertEqual(tools.project_file_request('muéstrame el fichero README.md del proyecto'), 'README.md')
        self.assertEqual(tools.project_file_request('contenido de src/app.rs'), 'src/app.rs')
        self.assertIsNone(tools.project_file_request('escribe una función en Python'))
        self.assertIsNone(tools.project_file_request('¿qué tiempo hará mañana?'))

    def test_project_file_read_is_bounded_and_confined(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'src').mkdir()
            (root / 'src/main.py').write_text('uno\ndos\n', encoding='utf-8')
            result = tools.read_project_file(root, 'src/main.py')
            self.assertTrue(result.ok)
            self.assertIn('   1  uno', result.text)
            self.assertIn('Archivo: src/main.py', result.text)
            outside = root.parent / 'outside.txt'
            outside.write_text('secreto')
            self.addCleanup(outside.unlink, missing_ok=True)
            for request in ('../outside.txt', str(outside), 'src/missing.py'):
                self.assertFalse(tools.read_project_file(root, request).ok)
            (root / 'link.txt').symlink_to(outside)
            self.assertFalse(tools.read_project_file(root, 'link.txt').ok)
            self.assertFalse(tools.read_project_file(root, 'src').ok)
            (root / '.env').write_text('TOKEN=secreto')
            (root / 'server.key').write_text('privada')
            self.assertFalse(tools.read_project_file(root, '.env').ok)
            self.assertFalse(tools.read_project_file(root, 'server.key').ok)

    def test_project_file_read_rejects_binary_and_truncates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'bin.dat').write_bytes(b'ABC\x00DEF')
            self.assertFalse(tools.read_project_file(root, 'bin.dat').ok)
            (root / 'large.txt').write_text('línea\n' * 1000, encoding='utf-8')
            result = tools.read_project_file(root, 'large.txt', max_bytes=64, max_lines=2)
            self.assertTrue(result.ok)
            self.assertIn('truncado', result.text)
            self.assertIn('   2  línea', result.text)
            self.assertNotIn('   3  línea', result.text)

    def test_project_runner_times_out_and_honours_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            stop = threading.Event()
            result = tools.run_project_tests([sys.executable, '-c', 'import time; time.sleep(10)'], d, stop, timeout=.2)
            self.assertFalse(result.ok)
            self.assertIn('interrumpidas', result.text)
            stop.set()
            result = tools.run_project_tests([sys.executable, '-c', 'import time; time.sleep(10)'], d, stop)
            self.assertFalse(result.ok)
            self.assertIn('canceladas', result.text)


if __name__ == '__main__':
    unittest.main()
