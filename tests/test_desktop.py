"""Opt-in real GTK/AT-SPI test with a fake backend and isolated history."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

RUN = os.environ.get('GENESYS_UI_TEST') == '1'
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(RUN, 'Set GENESYS_UI_TEST=1 with an active GNOME session')
class DesktopTests(unittest.TestCase):
    def test_chat_tools_and_history_restore(self):
        import gi
        gi.require_version('Atspi', '2.0')
        from gi.repository import Atspi, Gio, GLib
        Atspi.init()
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            fake = base / 'backend'
            fake.write_text('''#!/usr/bin/python3
import json,sys
print(json.dumps({'type':'legacy_history','messages':[]}),flush=True)
print(json.dumps({'type':'ready','text':'Modelo de prueba listo'}),flush=True)
for line in sys.stdin:
 request=json.loads(line)
 if request.get('action')=='quit': break
 if request.get('action')=='chat':
  print(json.dumps({'type':'answer','text':'Respuesta de prueba'}),flush=True)
''')
            fake.chmod(0o755)
            mute = base / 'spd-say'
            mute.write_text('#!/bin/sh\nexit 0\n')
            mute.chmod(0o755)
            env = dict(os.environ, GENESYS_HOME=str(base / 'data'), GENESYS_BACKEND=str(fake),
                       GENESYS_CUDA_PROMPT='0',
                       PATH=str(base) + os.pathsep + os.environ.get('PATH', ''))
            log = tempfile.TemporaryFile(mode='w+')
            self.addCleanup(log.close)

            def start():
                process = subprocess.Popen(['/usr/bin/python3', str(ROOT / 'genesys_da.py')], env=env, stdout=log, stderr=log)
                self.addCleanup(lambda: process.poll() is None and process.terminate())
                return process

            def application(pid):
                desktop = Atspi.get_desktop(0)
                for i in range(desktop.get_child_count()):
                    try:
                        app = desktop.get_child_at_index(i)
                        if app.get_process_id() == pid:
                            return app
                    except Exception:
                        pass
                return None

            def nodes(node):
                yield node
                for i in range(node.get_child_count()):
                    yield from nodes(node.get_child_at_index(i))

            def wait_for(predicate, seconds=15):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    result = predicate()
                    if result:
                        return result
                    time.sleep(.15)
                log.seek(0)
                self.fail('La interfaz no alcanzó el estado esperado: ' + log.read()[-2000:])

            process = start()
            app = wait_for(lambda: application(process.pid))
            window = wait_for(lambda: next((n for n in nodes(app) if n.get_role_name() == 'frame' and n.get_name() == 'Genesys Desktop Agent'), None))
            # Hide the window, then send the same root menu-open event that
            # Ubuntu's AppIndicator extension emits on a primary click.
            process.send_signal(signal.SIGUSR1)
            wait_for(lambda: not window.get_state_set().contains(Atspi.StateType.SHOWING))
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            items = bus.call_sync('org.kde.StatusNotifierWatcher', '/StatusNotifierWatcher',
                                  'org.freedesktop.DBus.Properties', 'Get',
                                  GLib.Variant('(ss)', ('org.kde.StatusNotifierWatcher', 'RegisteredStatusNotifierItems')),
                                  None, Gio.DBusCallFlags.NONE, 3000, None).unpack()[0]
            destination = None
            for item in items:
                if not item.endswith('/genesys_da_voice'):
                    continue
                name = item.split('@', 1)[0]
                pid = bus.call_sync('org.freedesktop.DBus', '/org/freedesktop/DBus',
                                    'org.freedesktop.DBus', 'GetConnectionUnixProcessID',
                                    GLib.Variant('(s)', (name,)), None, Gio.DBusCallFlags.NONE, 3000, None).unpack()[0]
                if pid == process.pid:
                    destination = name
                    break
            self.assertIsNotNone(destination)
            bus.call_sync(destination, '/org/ayatana/NotificationItem/genesys_da_voice/Menu',
                          'com.canonical.dbusmenu', 'Event',
                          GLib.Variant('(isvu)', (0, 'opened', GLib.Variant('s', ''), 0)),
                          None, Gio.DBusCallFlags.NONE, 3000, None)
            wait_for(lambda: window.get_state_set().contains(Atspi.StateType.SHOWING))
            wait_for(lambda: next((n for n in nodes(app) if n.get_name() == 'Memoria' and n.get_role_name() == 'push button'), None)).do_action(0)
            history = base / 'data/chat/history.json'
            data = wait_for(lambda: json.loads(history.read_text()) if history.exists() and len(json.loads(history.read_text())['messages']) >= 2 else None)
            self.assertEqual(data['messages'][1]['tool'], 'memory')
            self.assertIn('Memoria RAM', data['messages'][1]['text'])
            wait_for(lambda: next((n for n in nodes(app) if n.get_name() == 'Red' and n.get_role_name() == 'push button'), None)).do_action(0)
            data = wait_for(lambda: json.loads(history.read_text()) if len(json.loads(history.read_text())['messages']) >= 4 and json.loads(history.read_text())['messages'][-1].get('tool') == 'network' else None)
            self.assertIn('Direcciones IPv4 locales', data['messages'][-1]['text'])
            text_input = wait_for(lambda: next((n for n in nodes(app) if n.get_role_name() == 'text' and n.get_editable_text_iface()), None))
            text_input.get_editable_text_iface().set_text_contents('Hola Genesys Desktop Agent')
            wait_for(lambda: next((n for n in nodes(app) if n.get_name() == 'Enviar' and n.get_role_name() == 'push button'), None)).do_action(0)
            data = wait_for(lambda: json.loads(history.read_text()) if len(json.loads(history.read_text())['messages']) >= 6 else None)
            self.assertEqual(data['messages'][-1]['text'], 'Respuesta de prueba')
            process.terminate()
            process.wait(timeout=10)
            reopened = start()
            reopened_app = wait_for(lambda: application(reopened.pid))
            wait_for(lambda: any(n.get_name() == 'Respuesta de prueba' for n in nodes(reopened_app)))
            reopened.terminate()
            reopened.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
