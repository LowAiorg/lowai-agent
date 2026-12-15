import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import genesys_da


class FlowTests(unittest.TestCase):
    def make_app(self):
        app = genesys_da.GenesysDesktopAgent.__new__(genesys_da.GenesysDesktopAgent)
        app.ready = False
        app.failed = False
        app.pending = None
        app.pending_agent = False
        app.pending_code = False
        app.context_size = None
        app.metrics_label = Mock()
        app.conversation_label = Mock()
        app.title_pending = set()
        app.title_requests = {}
        app.title_deferred = {}
        app.last_message_id = None
        app.pending_id = None
        app.map_visible = False
        app.map_webview = None
        app.map_unavailable = False
        app.map_place = None
        app.busy = False
        app.in_flight = None
        app.followup = None
        app.project_loaded = False
        app.project_root = '/tmp/project'
        app.cancel_event = None
        app.tool_thread = None
        app.agent_thread = None
        app.plan_lock = threading.Lock()
        app.plan_id = None
        app.plan_event = None
        app.plan_result = None
        app.backend_lock = threading.Lock()
        app.agent_button = Mock()
        app.agent_button.get_active.return_value = False
        app.downloading = False
        app.download_cancelled = False
        app.window = Mock()
        app.open_chat = Mock()
        app.recording = None
        app.spoken_input = False
        app.restart_button = Mock()
        app.cancel_button = Mock()
        app.store = Mock()
        app.store.messages = [{'role': 'user', 'text': 'Hola'}]
        app.set_status = Mock()
        app._update_actions = Mock()
        app._append = Mock(return_value=True)
        app._speak = Mock()
        app.process = Mock(stdin=io.StringIO())
        app.process.poll.return_value = None
        app.backend = Path('/tmp/genesys-da-backend')
        return app

    @patch('genesys_da.threading.Thread')
    def test_maybe_title_sets_provisional_and_requests_model(self, thread):
        app = self.make_app()
        app.ready = True
        app.store.messages = [{'role': 'user', 'text': 'Rust y memoria'},
                              {'role': 'assistant', 'text': 'Un lenguaje.'}]
        app.store.conversation_id = 'c1'
        app.store.title = 'Nueva conversación'
        app.store.set_title = Mock()
        app._maybe_title()
        app.store.set_title.assert_called_with('c1', 'Rust y memoria')
        thread.assert_called_once()

    @patch('genesys_da.threading.Thread')
    def test_title_is_deferred_until_model_ready(self, thread):
        app = self.make_app()
        app.ready = False
        app.store.messages = [{'role': 'user', 'text': 'hola'},
                              {'role': 'tool', 'text': 'resultado'}]
        app.store.conversation_id = 'c1'
        app.store.title = 'Nueva conversación'
        app.store.set_title = Mock()
        app._maybe_title()
        self.assertIn('c1', app.title_deferred)
        thread.assert_not_called()
        app.handle({'type': 'ready', 'text': 'Lista', 'n_ctx': 4096})
        self.assertNotIn('c1', app.title_deferred)
        thread.assert_called_once()

    def test_title_event_updates_conversation(self):
        app = self.make_app()
        app.store.conversation_id = 'c1'
        app.store.set_title = Mock()
        app.title_requests = {'r1': 'c1'}
        app.handle({'type': 'title', 'id': 'r1', 'text': '"Rust básico"'})
        app.store.set_title.assert_called_once_with('c1', 'Rust básico')

    def test_git_read_request_uses_tool(self):
        app = self.make_app()
        app._request_git = Mock()
        self.assertTrue(app.submit_text('git status'))
        app._request_git.assert_called_once_with('git.status')

    def test_map_request_opens_embedded_map(self):
        app = self.make_app()
        app._show_map = Mock()
        self.assertTrue(app.submit_text('enséñame Madrid'))
        app._show_map.assert_called_once_with('Madrid')

    def test_open_request_uses_tool(self):
        app = self.make_app()
        app._request_open = Mock()
        self.assertTrue(app.submit_text('abre el archivo a.txt con la aplicación'))
        app._request_open.assert_called_once_with('a.txt')

    def test_deterministic_create_uses_project_write(self):
        app = self.make_app()
        app._request_project_write = Mock()
        app.failed = True  # no depende del modelo
        self.assertTrue(app.submit_text('crea el archivo notas.txt con el texto hola'))
        app._request_project_write.assert_called_once_with('notas.txt', 'hola')

    def test_deterministic_list_uses_project_list(self):
        app = self.make_app()
        app._request_project_list = Mock()
        self.assertTrue(app.submit_text('lista los archivos de la carpeta src'))
        app._request_project_list.assert_called_once_with('src')

    def test_deterministic_search_uses_project_search(self):
        app = self.make_app()
        app._request_project_search = Mock()
        self.assertTrue(app.submit_text('busca def saludo en los archivos del proyecto'))
        app._request_project_search.assert_called_once_with('def saludo', '.')

    def test_folder_analysis_uses_deterministic_route(self):
        app = self.make_app()
        app._request_project_analysis = Mock()
        self.assertTrue(app.submit_text('analiza /home/x/Documentos'))
        app._request_project_analysis.assert_called_once_with('/home/x/Documentos', 'analyze')

    def test_folder_count_handles_the_stuck_command(self):
        app = self.make_app()
        app._request_project_analysis = Mock()
        self.assertTrue(app.submit_text('ejecuta /home/x/Documentos dime cuantos archivos hay'))
        app._request_project_analysis.assert_called_once_with('/home/x/Documentos', 'count')

    def test_explicit_sandbox_request_uses_tool(self):
        app = self.make_app()
        app._request_sandbox = Mock()
        self.assertTrue(app.submit_text(
            'ejecuta en el sandbox este código Python: print(5+5)'))
        app._request_sandbox.assert_called_once_with('print(5+5)')

    @patch('genesys_da.threading.Thread')
    def test_coding_request_uses_code_mode(self, thread):
        app = self.make_app()
        app.ready = True
        self.assertTrue(app.submit_text(
            'puedes hacer una funcion en python que me pregunte mi fecha de nacimiento '
            'y me diga los años que tengo??'))
        payload = json.loads(app.process.stdin.getvalue())
        self.assertEqual(payload['action'], 'code')
        self.assertEqual(app.in_flight, 'chat')
        thread.assert_not_called()

    @patch('genesys_da.threading.Thread')
    def test_coding_request_waits_for_model(self, thread):
        app = self.make_app()
        app.ready = False
        self.assertTrue(app.submit_text('escribe un programa en Python'))
        self.assertTrue(app.pending_code)
        app.handle({'type': 'ready', 'text': 'Lista', 'n_ctx': 4096})
        payload = json.loads(app.process.stdin.getvalue())
        self.assertEqual(payload['action'], 'code')
        self.assertFalse(app.pending_code)
        thread.assert_not_called()

    def test_answer_and_ready_update_metrics(self):
        app = self.make_app()
        app.handle({'type': 'ready', 'text': 'Lista', 'n_ctx': 4096})
        self.assertEqual(app.context_size, 4096)
        app.handle({'type': 'answer', 'text': 'hola',
                    'usage': {'tokens_per_second': 10.5, 'completion_tokens': 20,
                              'prompt_tokens': 100, 'n_ctx': 4096}})
        text = app.metrics_label.set_text.call_args.args[0]
        self.assertIn('4096', text)
        self.assertIn('10.5 tok/s', text)
        self.assertIn('20 tok', text)

    def test_chat_history_excludes_current_message_by_id(self):
        app = self.make_app()
        app.store.messages = [
            {'id': '1', 'role': 'user', 'text': 'antes'},
            {'id': '2', 'role': 'tool', 'text': 'resultado'},
            {'id': '3', 'role': 'user', 'text': 'actual'},
        ]
        history = app._chat_history(exclude_id='3')
        self.assertEqual([item['text'] for item in history], ['antes', 'resultado'])

    def test_project_followup_is_persisted_as_user_message(self):
        app = self.make_app()
        app.in_flight = 'project'
        app.followup = 'resume los archivos'
        app._append = Mock(return_value=True)
        app._dispatch_chat = Mock()
        app.handle({'type': 'done', 'text': 'Proyecto indexado'})
        app._append.assert_any_call('tool', 'Proyecto indexado', tool='project')
        app._append.assert_any_call('user', 'Analiza el proyecto seleccionado: resume los archivos')
        app._dispatch_chat.assert_called_once_with(
            'Analiza el proyecto seleccionado: resume los archivos', None)

    def test_model_catalog_and_selection(self):
        models = genesys_da.load_models_catalog()
        self.assertGreaterEqual(len(models), 20)
        self.assertIn('qwen2.5-1.5b', [entry['id'] for entry in models])
        with tempfile.TemporaryDirectory() as d, patch('genesys_da.HOME', Path(d)):
            models_dir = Path(d) / 'models'
            models_dir.mkdir()
            current = next(entry for entry in models if entry['id'] == 'qwen2.5-1.5b')
            current_path = models_dir / 'actual.gguf'
            current_path.write_text('modelo', encoding='utf-8')
            genesys_da.write_config({
                'model': {'name': current['name'], 'path': str(current_path), 'chat_template': 'auto'},
                'otra': 'se conserva',
            })
            config = genesys_da.read_config()
            self.assertEqual(genesys_da.current_model_id(models, config), 'qwen2.5-1.5b')
            self.assertTrue(genesys_da.model_installed(current, config))
            self.assertFalse(genesys_da.apply_model('qwen2.5-1.5b', models, config))
            self.assertTrue(genesys_da.apply_model('qwen2.5-0.5b', models, config))
            updated = genesys_da.read_config()
            self.assertEqual(updated['model']['name'], 'Qwen2.5-0.5B-Instruct')
            self.assertEqual(updated['model']['n_ctx'], 8192)
            self.assertEqual(updated['model']['chat_template'], 'auto')
            self.assertTrue(updated['model']['path'].endswith('qwen2.5-0.5b.gguf'))
            self.assertEqual(updated['otra'], 'se conserva')
            self.assertEqual(stat.S_IMODE((Path(d) / 'config.json').stat().st_mode), 0o600)

    def test_selecting_current_model_updates_old_template_without_changing_path(self):
        models = genesys_da.load_models_catalog()
        entry = next(item for item in models if item['id'] == 'gemma3-4b')
        with tempfile.TemporaryDirectory() as d, patch('genesys_da.HOME', Path(d)):
            path = Path(d) / 'existing.gguf'
            path.write_bytes(b'GGUF')
            config = {'model': {'name': entry['name'], 'path': str(path), 'chat_template': 'chatml'}}
            self.assertTrue(genesys_da.apply_model(entry['id'], models, config))
            self.assertEqual(genesys_da.read_config()['model']['path'], str(path))
            self.assertEqual(genesys_da.read_config()['model']['chat_template'], 'auto')
            config['model']['chat_template'] = 'manual:chatml'
            self.assertFalse(genesys_da.apply_model(entry['id'], models, config))

    @patch('genesys_da.GLib.idle_add')
    @patch('genesys_da.subprocess.Popen')
    def test_backend_respects_cuda_layer_override_and_forces_cpu(self, popen, idle):
        app = self.make_app()
        process = Mock()
        process.stdout = []
        process.stderr = io.StringIO('')
        process.returncode = 0
        popen.return_value = process
        with patch.dict('genesys_da.os.environ', {'GENESYS_N_GPU_LAYERS': '10'}):
            app.backend = Path('/tmp/genesys-da-backend-cuda')
            app.start_backend()
            self.assertEqual(popen.call_args.kwargs['env']['GENESYS_N_GPU_LAYERS'], '10')
            app.backend = Path('/tmp/genesys-da-backend-avx2')
            app.start_backend()
            self.assertEqual(popen.call_args.kwargs['env']['GENESYS_N_GPU_LAYERS'], '0')

    @patch('genesys_da.GLib.idle_add')
    @patch('genesys_da.subprocess.Popen')
    def test_native_backend_abort_reports_stderr(self, popen, idle):
        app = self.make_app()
        process = Mock()
        process.stdout = []
        process.stderr = io.StringIO('CUDA error: out of memory\n')
        process.returncode = -6
        popen.return_value = process
        app.start_backend()
        events = [call.args[1] for call in idle.call_args_list
                  if len(call.args) > 1 and isinstance(call.args[1], dict)]
        self.assertTrue(any('CUDA error: out of memory' in event.get('text', '')
                            for event in events))

    def test_map_urls_and_provider_setting(self):
        osm = genesys_da.map_url('Madrid', 'osm')
        google = genesys_da.map_url('Madrid', 'google')
        self.assertIn('openstreetmap.org', osm)
        self.assertIn('Madrid', osm)
        self.assertIn('google.com', google)
        self.assertIn('Madrid', google)
        self.assertIn('<iframe', genesys_da.google_map_html('Madrid'))
        self.assertIn('Madrid', genesys_da.google_map_html('Madrid'))
        with tempfile.TemporaryDirectory() as d, patch('genesys_da.HOME', Path(d)):
            self.assertEqual(genesys_da.read_map_provider(), 'osm')
            genesys_da.write_map_provider('google')
            self.assertEqual(genesys_da.read_map_provider(), 'google')
            genesys_da.write_map_provider('osm')
            self.assertEqual(genesys_da.read_map_provider(), 'osm')

    def test_input_history_navigation_preserves_draft(self):
        history = ['uno', 'dos']
        text, index, draft = genesys_da.navigate_history(history, None, '', 'up', 'borrador')
        self.assertEqual((text, index, draft), ('dos', 1, 'borrador'))
        text, index, draft = genesys_da.navigate_history(history, index, draft, 'up', 'borrador')
        self.assertEqual((text, index, draft), ('uno', 0, 'borrador'))
        text, index, draft = genesys_da.navigate_history(history, index, draft, 'up', 'borrador')
        self.assertEqual((text, index), ('uno', 0))
        text, index, draft = genesys_da.navigate_history(history, index, draft, 'down', 'borrador')
        self.assertEqual((text, index), ('dos', 1))
        text, index, draft = genesys_da.navigate_history(history, index, draft, 'down', 'borrador')
        self.assertEqual((text, index, draft), ('borrador', None, 'borrador'))

    def test_conversation_text_includes_every_message(self):
        text = genesys_da.conversation_text([
            {'role': 'user', 'text': 'pregunta', 'timestamp': '2026-01-01T10:00:00+00:00'},
            {'role': 'assistant', 'text': 'respuesta', 'timestamp': '2026-01-01T10:00:01+00:00'},
            {'role': 'tool', 'text': 'resultado', 'timestamp': '2026-01-01T10:00:02+00:00'},
        ], 'Título de prueba')
        self.assertIn('Título de prueba', text)
        self.assertIn('pregunta', text)
        self.assertIn('respuesta', text)
        self.assertIn('resultado', text)
        self.assertIn('Herramienta', text)

    def test_chat_history_is_bounded(self):
        app = self.make_app()
        app.ready = True
        app.store.messages = [
            {'role': 'user', 'text': 'x' * 5000},
            {'role': 'assistant', 'text': 'y' * 5000},
            {'role': 'tool', 'text': 'z' * 5000},
            {'role': 'user', 'text': 'nuevo'},
        ]
        app._dispatch_chat('nuevo')
        payload = json.loads(app.process.stdin.getvalue())
        self.assertLessEqual(sum(len(message['text']) for message in payload['history']), 8000)
        self.assertEqual(payload['text'], 'nuevo')

    def test_request_waits_for_model_and_then_is_sent_with_history(self):
        app = self.make_app()
        app._dispatch_chat('Hola')
        self.assertEqual(app.pending, 'Hola')
        self.assertTrue(app.busy)
        self.assertIn('Cargando modelo', app.set_status.call_args.args[0])
        self.assertEqual(app.process.stdin.getvalue(), '')
        app.handle({'type': 'ready', 'text': 'Lista'})
        self.assertIsNone(app.pending)
        self.assertTrue(app.busy)
        self.assertIn('"history": []', app.process.stdin.getvalue())

    @patch('genesys_da.threading.Thread')
    def test_temperature_uses_tool_even_when_model_is_not_ready(self, thread):
        app = self.make_app()
        self.assertTrue(app.submit_text('¿Qué temperatura tiene mi ordenador?'))
        self.assertEqual(app.in_flight, 'tool')
        thread.assert_called_once()
        self.assertEqual(thread.call_args.kwargs['args'], ('temperature',))
        self.assertEqual(app.process.stdin.getvalue(), '')

    @patch('genesys_da.threading.Thread')
    def test_local_tools_work_if_model_failed(self, thread):
        app = self.make_app()
        app.failed = True
        self.assertTrue(app.submit_text('¿Cuánta memoria RAM tengo?'))
        self.assertEqual(app.in_flight, 'tool')
        thread.assert_called_once()

    def test_stale_backend_stop_is_ignored(self):
        app = self.make_app()
        app.process = Mock()
        app.backend_stopped(Mock())
        self.assertFalse(app.failed)

    def test_backend_exit_clears_pending_without_losing_message(self):
        app = self.make_app()
        app.pending = 'Hola'
        app.busy = True
        app.in_flight = 'chat'
        app.backend_stopped()
        app._append.assert_called_once()
        self.assertFalse(app.busy)
        self.assertTrue(app.failed)

    @patch('genesys_da.threading.Thread')
    @patch('genesys_da.system_tools.project_test_command', return_value=['/usr/bin/python3', '-m', 'unittest', 'discover'])
    @patch('genesys_da.Gtk.MessageDialog')
    def test_project_execution_requires_explicit_confirmation(self, dialog_class, _command, thread):
        app = self.make_app()
        dialog = dialog_class.return_value
        dialog.run.return_value = genesys_da.Gtk.ResponseType.CANCEL
        app._request_project_tests('ejecuta las pruebas')
        thread.assert_not_called()
        self.assertFalse(app.busy)
        dialog.run.return_value = genesys_da.Gtk.ResponseType.OK
        app._request_project_tests('ejecuta las pruebas')
        thread.assert_called_once()
        self.assertEqual(app.in_flight, 'project_tests')
        self.assertTrue(app.busy)

    @patch('genesys_da.threading.Thread')
    def test_local_tool_runs_while_chat_waits_for_model(self, thread):
        app = self.make_app()
        app.busy = True
        app.in_flight = 'chat'
        app.pending = 'Hola'
        self.assertTrue(app.submit_text('¿Cuánta memoria RAM tengo?'))
        self.assertEqual(app.in_flight, 'tool')
        self.assertEqual(app.pending, 'Hola')
        thread.assert_called_once()
        app.ready = True
        app._finish_tool(genesys_da.system_tools.ToolResult('memory', 'Memoria RAM', 'Total: 1 GiB'))
        self.assertIsNone(app.pending)
        self.assertIn('"text": "Hola"', app.process.stdin.getvalue())

    @patch('genesys_da.threading.Thread')
    def test_agent_task_waits_for_model_and_starts_after_ready(self, thread):
        app = self.make_app()
        app.ready = False
        self.assertTrue(app.submit_text('crea un archivo nuevo.txt'))
        self.assertTrue(app.pending_agent)
        self.assertEqual(app.in_flight, 'chat')
        app.handle({'type': 'ready', 'text': 'Lista'})
        self.assertEqual(app.in_flight, 'agent')
        self.assertFalse(app.pending_agent)
        thread.assert_called()

    @patch('genesys_da.threading.Thread')
    def test_multi_host_query_runs_all_tools(self, thread):
        app = self.make_app()
        self.assertTrue(app.submit_text('consulta la temperatura y la memoria del equipo'))
        self.assertEqual(app.in_flight, 'tool')
        self.assertEqual(thread.call_args.kwargs['args'], (['temperature', 'memory'],))

    @patch('genesys_da.threading.Thread')
    def test_agent_mode_forces_planner_even_for_fast_queries(self, thread):
        app = self.make_app()
        app.ready = True
        app.agent_button.get_active.return_value = True
        self.assertTrue(app.submit_text('¿Qué temperatura tiene mi ordenador?'))
        self.assertEqual(app.in_flight, 'agent')
        thread.assert_called_once()

    def test_plan_response_is_correlated_by_id(self):
        app = self.make_app()
        app.plan_id = 'abc'
        app.plan_event = threading.Event()
        app.handle({'type': 'plan', 'id': 'abc', 'text': '{"final":"ok"}'})
        self.assertEqual(app.plan_result, '{"final":"ok"}')
        self.assertTrue(app.plan_event.is_set())

    @patch('genesys_da.threading.Thread')
    def test_help_and_network_route_to_local_tools(self, thread):
        app = self.make_app()
        self.assertTrue(app.submit_text('¿Qué herramientas tienes?'))
        self.assertEqual(thread.call_args.kwargs['args'], ('help',))
        app.busy = False
        app.in_flight = None
        thread.reset_mock()
        self.assertTrue(app.submit_text('¿Cuál es mi IP local?'))
        self.assertEqual(thread.call_args.kwargs['args'], ('network',))

    @patch('genesys_da.threading.Thread')
    def test_file_request_reads_only_selected_project(self, thread):
        app = self.make_app()
        with patch('genesys_da.system_tools.project_file_request', return_value='src/main.py'):
            self.assertTrue(app.submit_text('lee el archivo src/main.py'))
        self.assertEqual(app.in_flight, 'tool')
        thread.assert_called_once()
        self.assertEqual(thread.call_args.kwargs['args'], ('/tmp/project', 'src/main.py'))

    @patch('genesys_da.threading.Thread')
    def test_explicit_file_read_wins_over_tool_keywords(self, thread):
        app = self.make_app()
        with patch('genesys_da.system_tools.project_file_request', return_value='cpu.txt'), \
                patch('genesys_da.system_tools.identify', return_value='cpu') as identify:
            self.assertTrue(app.submit_text('lee el archivo cpu.txt'))
        self.assertEqual(thread.call_args.kwargs['args'], ('/tmp/project', 'cpu.txt'))
        identify.assert_not_called()

    def test_download_progress_and_cancel(self):
        app = self.make_app()
        app.process.poll.return_value = None
        app.handle({'type': 'download', 'downloaded': 50 * 1024 * 1024, 'total': 100 * 1024 * 1024})
        self.assertTrue(app.downloading)
        self.assertIn('50 %', app.set_status.call_args.args[0])
        app.pending = 'Hola'
        app.handle({'type': 'download', 'downloaded': 50, 'total': 100})
        self.assertIn('mensaje en cola', app.set_status.call_args.args[0])
        app.pending = None
        app._cancel_tool(None)
        self.assertTrue(app.download_cancelled)
        app.process.terminate.assert_called_once()
        app.handle({'type': 'error', 'text': 'Descarga cancelada por el usuario'})
        app._append.assert_not_called()
        app.backend_stopped()
        app._append.assert_called_once()
        self.assertFalse(app.downloading)

    @patch('genesys_da.threading.Thread')
    def test_restart_starts_backend_after_failure(self, thread):
        app = self.make_app()
        app.process.poll.return_value = 1
        app.failed = True
        app._restart_backend()
        self.assertFalse(app.failed)
        thread.assert_called_once()

    def test_split_code_separates_fenced_blocks(self):
        parts = genesys_da.split_code('Hola\n```py\nprint(1)\n```\nAdiós')
        self.assertEqual([part[0] for part in parts], [False, True, False])
        self.assertEqual(parts[1][1], 'print(1)')
        self.assertEqual(parts[1][2], 'py')
        self.assertEqual(genesys_da.split_code('sin código'), [(False, 'sin código', '')])

    def test_choose_backend_falls_back_to_cpu_without_nvidia(self):
        with patch('genesys_da.read_backend_mode', return_value='cuda'), \
                patch('genesys_da.cuda_backend', return_value=Path('/tmp/cuda')), \
                patch('genesys_da.cpu_backend', return_value=Path('/tmp/cpu')), \
                patch('genesys_da.nvidia_info', return_value=None):
            self.assertEqual(genesys_da.choose_backend(), Path('/tmp/cpu'))

    def test_choose_backend_uses_cuda_when_available(self):
        with patch('genesys_da.read_backend_mode', return_value='cuda'), \
                patch('genesys_da.cuda_backend', return_value=Path('/tmp/cuda')), \
                patch('genesys_da.cpu_backend', return_value=Path('/tmp/cpu')), \
                patch('genesys_da.nvidia_info', return_value='Quadro K2200'), \
                patch('genesys_da.missing_cuda_libraries', return_value=[]):
            self.assertEqual(genesys_da.choose_backend(), Path('/tmp/cuda'))

    def test_choose_backend_rejects_missing_cuda_libraries(self):
        with patch('genesys_da.read_backend_mode', return_value='cuda'), \
                patch('genesys_da.cuda_backend', return_value=Path('/tmp/cuda')), \
                patch('genesys_da.cpu_backend', return_value=Path('/tmp/cpu')), \
                patch('genesys_da.nvidia_info', return_value='Quadro K2200'), \
                patch('genesys_da.missing_cuda_libraries',
                      return_value=[('libcudart.so.12', 'libcudart12', True)]):
            self.assertEqual(genesys_da.choose_backend(), Path('/tmp/cpu'))

    def test_backend_mode_roundtrip(self):
        with tempfile.TemporaryDirectory() as d, patch('genesys_da.HOME', Path(d)):
            genesys_da.write_backend_mode('cuda')
            self.assertEqual(genesys_da.read_backend_mode(), 'cuda')
            genesys_da.write_backend_mode('cpu')
            self.assertEqual(genesys_da.read_backend_mode(), 'cpu')

    @patch('genesys_da.threading.Thread')
    def test_apply_backend_mode_restarts_with_cuda(self, thread):
        app = self.make_app()
        app.backend = Path('/tmp/cpu')
        with patch('genesys_da.write_backend_mode') as write, \
                patch('genesys_da.cuda_backend', return_value=Path('/tmp/cuda')), \
                patch('genesys_da.nvidia_info', return_value='Quadro K2200'), \
                patch('genesys_da.missing_cuda_libraries', return_value=[]), \
                patch('genesys_da.choose_backend', return_value=Path('/tmp/cuda')):
            app._apply_backend_mode('cuda')
        write.assert_called_once_with('cuda')
        thread.assert_called_once()
        self.assertIsNone(app.in_flight)

    def test_apply_backend_mode_rejects_missing_cuda_libraries(self):
        app = self.make_app()
        app.backend = Path('/tmp/cpu')
        with patch('genesys_da.write_backend_mode') as write, \
                patch('genesys_da.cuda_backend', return_value=Path('/tmp/cuda')), \
                patch('genesys_da.nvidia_info', return_value='Quadro K2200'), \
                patch('genesys_da.missing_cuda_libraries',
                      return_value=[('libcudart.so.12', 'libcudart12', True)]):
            app._apply_backend_mode('cuda')
        write.assert_not_called()
        self.assertEqual(app.backend, Path('/tmp/cpu'))

    def test_apply_backend_mode_rejects_missing_cuda(self):
        app = self.make_app()
        app.backend = Path('/tmp/cpu')
        with patch('genesys_da.write_backend_mode') as write, \
                patch('genesys_da.cuda_backend', return_value=None), \
                patch('genesys_da.nvidia_info', return_value=None):
            app._apply_backend_mode('cuda')
        write.assert_not_called()
        self.assertEqual(app.backend, Path('/tmp/cpu'))

    @patch('genesys_da.threading.Thread')
    def test_restart_engine_starts_new_backend(self, thread):
        app = self.make_app()
        app.backend = Path('/tmp/genesys-da-backend-cuda')
        app._restart_engine()
        thread.assert_called_once()
        self.assertFalse(app.ready)
        self.assertFalse(app.failed)

    def test_theme_switches_for_dark_gnome(self):
        self.assertNotEqual(genesys_da.theme_css(False), genesys_da.theme_css(True))
        settings = Mock()
        settings.get_property.side_effect = lambda name: {
            'gtk-application-prefer-dark-theme': False, 'gtk-theme-name': 'Yaru-dark'}[name]
        self.assertTrue(genesys_da.is_dark_theme(settings))
        settings.get_property.side_effect = lambda name: {
            'gtk-application-prefer-dark-theme': False, 'gtk-theme-name': 'Yaru'}[name]
        self.assertFalse(genesys_da.is_dark_theme(settings))

    @patch('genesys_da.GLib.idle_add')
    def test_indicator_primary_open_reveals_chat(self, idle_add):
        app = self.make_app()
        app.open_chat = Mock()
        message = Mock()
        message.get_interface.return_value = 'com.canonical.dbusmenu'
        message.get_member.return_value = 'Event'
        message.get_path.return_value = '/org/ayatana/NotificationItem/genesys_da_voice/Menu'
        message.get_body.return_value.unpack.return_value = (0, 'opened', '', 0)
        self.assertIs(app._panel_message(None, message, True, None), message)
        idle_add.assert_called_once_with(app.open_chat)
        idle_add.reset_mock()
        message.get_body.return_value.unpack.return_value = (0, 'closed', '', 0)
        app._panel_message(None, message, True, None)
        idle_add.assert_not_called()


if __name__ == '__main__':
    unittest.main()


class InferenceSettingsTests(unittest.TestCase):
    def test_save_preserves_identity_and_unrelated_settings(self):
        with tempfile.TemporaryDirectory() as tmp, patch('genesys_da.HOME', Path(tmp)):
            config = {'model': {'path': '/models/gemma.gguf', 'sha256': 'hash'},
                      'generation': {'max_tokens': 100}, 'other': True}
            self.assertTrue(genesys_da.apply_inference_settings(config, 8192, 128, 10))
            saved = genesys_da.read_config()
            self.assertEqual(saved, config)
            self.assertEqual(saved['model']['path'], '/models/gemma.gguf')
            self.assertEqual(saved['model']['sha256'], 'hash')
            self.assertEqual(saved['generation']['max_tokens'], 100)
            self.assertEqual(saved['genesys_da_inference']['n_batch'], 128)
            self.assertFalse(genesys_da.apply_inference_settings(config, 8192, 128, 10))

    def test_invalid_settings_never_write(self):
        with patch('genesys_da.write_config') as write:
            for values in [(0, 128, 10), (8192, 0, 10), (128, 256, 10),
                           (8192, 128, -1), (8192, 128, 1000), (True, 1, 0)]:
                with self.subTest(values=values), self.assertRaises(ValueError):
                    genesys_da.apply_inference_settings({}, *values)
            write.assert_not_called()

    def test_failed_write_does_not_mutate_configuration(self):
        config = {'model': {'path': '/model.gguf'}}
        with patch('genesys_da.write_config', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                genesys_da.apply_inference_settings(config, 8192, 128, 10)
        self.assertEqual(config, {'model': {'path': '/model.gguf'}})

    def test_saved_settings_reach_backend_with_environment_precedence(self):
        config = {'model': {'n_gpu_layers': 10}, 'genesys_da_inference': {'n_batch': 128}}
        cuda = Path('/backend-cuda')
        env = genesys_da.inference_environment(config, cuda, {})
        self.assertEqual(env['GENESYS_N_GPU_LAYERS'], '10')
        self.assertEqual(env['ATEN_N_BATCH'], '128')
        env = genesys_da.inference_environment(config, cuda, {'ATEN_N_BATCH': '64', 'GENESYS_N_GPU_LAYERS': '5'})
        self.assertEqual(env['ATEN_N_BATCH'], '64')
        self.assertEqual(env['GENESYS_N_GPU_LAYERS'], '5')
        self.assertEqual(genesys_da.inference_environment(config, Path('/backend-cpu'), env)['GENESYS_N_GPU_LAYERS'], '0')
