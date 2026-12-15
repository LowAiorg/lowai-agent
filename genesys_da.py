#!/usr/bin/python3
"""Genesys Desktop Agent: chat local e indicador de GNOME."""
import ctypes
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid

import gi
gi.require_version('Gtk', '3.0')
gi.require_version('Gdk', '3.0')
from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from conversation_store import ConversationStore, DEFAULT_TITLE
import agent_loop
import system_tools

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get('GENESYS_HOME', Path.home() / '.local/share/genesys-da'))


def cuda_backend():
    env = os.environ.get('GENESYS_CUDA_BACKEND')
    if env and Path(env).is_file():
        return Path(env)
    for candidate in (ROOT / 'genesys-da-backend-cuda', ROOT / '.build/genesys-da-backend-cuda'):
        if candidate.is_file():
            return candidate
    return None


def cpu_backend():
    env = os.environ.get('GENESYS_CPU_BACKEND')
    if env and Path(env).is_file():
        return Path(env)
    if ROOT == Path('/usr/lib/genesys-da'):
        try:
            flags = next((line.split(':', 1)[1].split()
                          for line in Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('flags')), [])
        except OSError:
            flags = []
        needed = ('sse4_2', 'avx', 'avx2', 'fma', 'f16c', 'bmi2')
        variant = 'avx2' if all(flag in flags for flag in needed) else 'generic'
        return ROOT / f'genesys-da-backend-{variant}'
    local = ROOT / 'target/debug/genesys-da-backend'
    return local if local.is_file() else ROOT / 'memvid-agent-core/target/debug/genesys-da-backend'


def nvidia_info():
    if not shutil.which('nvidia-smi'):
        return None
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=4, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if result.returncode == 0 and lines else None


CUDA_LIBRARIES = (
    ('libcuda.so.1', 'libcuda1', False),
    ('libcudart.so.12', 'libcudart12', True),
    ('libcublas.so.12', 'libcublas12', True),
)
CUDA_PROMPT = 'cuda_prompt'


def cuda_library_available(soname):
    try:
        ctypes.CDLL(soname)
    except OSError:
        return False
    return True


def missing_cuda_libraries():
    return [(soname, package, installable)
            for soname, package, installable in CUDA_LIBRARIES
            if not cuda_library_available(soname)]


def cuda_install_argv(missing=None):
    if shutil.which('pkexec') is None:
        return None
    entries = missing_cuda_libraries() if missing is None else missing
    packages = sorted({package for _, package, installable in entries if installable})
    if not packages:
        return None
    return ['pkexec', 'apt-get', 'install', '-y', *packages]


def cuda_prompt_declined():
    try:
        return (HOME / CUDA_PROMPT).read_text(encoding='utf-8').strip() == 'declined'
    except OSError:
        return False


def write_cuda_prompt(value):
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = HOME / CUDA_PROMPT
    temp = path.with_name('.cuda_prompt.tmp')
    temp.write_text(value + '\n', encoding='utf-8')
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def read_backend_mode():
    try:
        value = (HOME / 'backend').read_text(encoding='utf-8').strip().lower()
    except OSError:
        return 'cpu'
    return value if value in ('cpu', 'cuda') else 'cpu'


def write_backend_mode(mode):
    if mode not in ('cpu', 'cuda'):
        raise ValueError('Modo de procesamiento no válido')
    path = HOME / 'backend'
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_name('.backend.tmp')
    temp.write_text(mode + '\n', encoding='utf-8')
    os.chmod(temp, 0o600)
    os.replace(temp, path)


MAP_PROVIDERS = {'osm': 'OpenStreetMap', 'google': 'Google Maps'}


def read_map_provider():
    try:
        value = (HOME / 'map_provider').read_text(encoding='utf-8').strip().lower()
    except OSError:
        return 'osm'
    return value if value in MAP_PROVIDERS else 'osm'


def write_map_provider(provider):
    if provider not in MAP_PROVIDERS:
        raise ValueError('Proveedor de mapas no válido')
    path = HOME / 'map_provider'
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_name('.map_provider.tmp')
    temp.write_text(provider + '\n', encoding='utf-8')
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def read_config():
    try:
        value = json.loads((HOME / 'config.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_config(config):
    if not isinstance(config, dict):
        raise ValueError('La configuración debe ser un objeto')
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = HOME / 'config.json'
    fd, temp = tempfile.mkstemp(prefix='.config-', dir=HOME)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(config, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
        directory = os.open(HOME, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_models_catalog():
    for path in (ROOT / 'models_catalog.json',
                 ROOT / 'memvid-agent-core' / 'src' / 'models_catalog.json'):
        try:
            values = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(values, list):
            continue
        catalog = [value for value in values
                   if isinstance(value, dict)
                   and isinstance(value.get('id'), str)
                   and isinstance(value.get('name'), str)
                   and isinstance(value.get('url'), str)]
        if catalog:
            return catalog
    return []


def current_model_id(models, config=None):
    config = config if isinstance(config, dict) else read_config()
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    name = model.get('name') if isinstance(model.get('name'), str) else ''
    path = model.get('path') if isinstance(model.get('path'), str) else ''
    url = model.get('download_url') if isinstance(model.get('download_url'), str) else ''
    stem = Path(path).stem if path else ''
    for entry in models:
        if (name and entry.get('name') == name) \
                or (stem and entry.get('id') == stem) \
                or (url and entry.get('url') == url):
            return entry.get('id')
    return None


def model_installed(entry, config=None):
    config = config if isinstance(config, dict) else read_config()
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    if isinstance(model.get('path'), str) and Path(model['path']).is_file() \
            and model.get('name') == entry.get('name'):
        return True
    return (HOME / 'models' / f"{entry.get('id')}.gguf").is_file()


def apply_model(model_id, models=None, config=None):
    models = models if models is not None else load_models_catalog()
    entry = next((item for item in models if item.get('id') == model_id), None)
    if entry is None:
        raise ValueError('Modelo no disponible en el catálogo')
    config = config if isinstance(config, dict) else read_config()
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    current_path = model.get('path') if isinstance(model.get('path'), str) else ''
    if model.get('name') == entry.get('name') and current_path and Path(current_path).is_file():
        desired = entry.get('chat_template') or 'auto'
        current_template = model.get('chat_template')
        if current_template == desired or (isinstance(current_template, str)
                                           and current_template.startswith('manual:')):
            return False
        model['chat_template'] = desired
        config['model'] = model
        write_config(config)
        return True
    path = HOME / 'models' / f"{entry['id']}.gguf"
    model.update({
        'path': str(path),
        'name': entry['name'],
        'n_ctx': int(entry.get('n_ctx_recommended') or model.get('n_ctx') or 4096),
        'chat_template': entry.get('chat_template') or 'auto',
        'download_url': entry['url'],
        'sha256': entry.get('sha256'),
    })
    config['model'] = model
    write_config(config)
    return True


def validate_inference_settings(context, batch, layers):
    for value, minimum, maximum, name in (
            (context, 128, 1048576, 'Contexto'),
            (batch, 1, 2048, 'Lote'), (layers, 0, 999, 'Capas GPU')):
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f'{name}: valor fuera de rango ({minimum}–{maximum})')
    if batch > context:
        raise ValueError('El lote no puede superar el contexto')


def apply_inference_settings(config, context, batch, layers):
    """Validate before persisting; preserve model identity and unrelated settings."""
    validate_inference_settings(context, batch, layers)
    import copy
    updated = copy.deepcopy(config)
    model = updated.setdefault('model', {})
    desktop = updated.setdefault('genesys_da_inference', {})
    model.update(n_ctx=context, n_gpu_layers=layers)
    desktop['n_batch'] = batch
    if updated == config:
        return False
    write_config(updated)
    config.clear()
    config.update(updated)
    return True


def inference_environment(config, backend, environment):
    env = dict(environment)
    model = config.get('model', {})
    desktop = config.get('genesys_da_inference', {})
    if 'cuda' in backend.name:
        env.setdefault('GENESYS_N_GPU_LAYERS', str(model.get('n_gpu_layers', 999)))
    else:
        env['GENESYS_N_GPU_LAYERS'] = '0'
    if 'n_batch' in desktop:
        env.setdefault('ATEN_N_BATCH', str(desktop['n_batch']))
    return env


def map_url(place, provider='osm'):
    """Fixed provider URLs; the place is always URL-encoded."""
    query = urllib.parse.quote_plus(str(place).strip())
    if provider == 'google':
        return f'https://maps.google.com/maps?q={query}&z=13&output=embed'
    return f'https://www.openstreetmap.org/search?query={query}'


def google_map_html(place):
    """Google's embed endpoint refuses to render as a top-level page."""
    query = urllib.parse.quote_plus(str(place).strip())
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<style>html,body,iframe{margin:0;padding:0;width:100%;height:100%;border:0}</style>'
        '</head><body><iframe src="https://maps.google.com/maps?q='
        + query
        + '&amp;z=13&amp;output=embed" allowfullscreen></iframe></body></html>'
    )


def webkit_module():
    """Load WebKit2GTK lazily so the rest of Genesys Desktop Agent works without it."""
    for version in ('4.1', '4.0'):
        try:
            gi.require_version('WebKit2', version)
            from gi.repository import WebKit2
            return WebKit2
        except (ImportError, ValueError):
            continue
    return None


def choose_backend():
    override = os.environ.get('GENESYS_BACKEND')
    if override:
        return Path(override)
    if read_backend_mode() == 'cuda':
        cuda = cuda_backend()
        if cuda and nvidia_info() and not missing_cuda_libraries():
            return cuda
    return cpu_backend()
VOSK_MODEL = Path(os.environ.get('GENESYS_VOSK_MODEL', '/usr/share/genesys-da/vosk-model-small-es-0.42' if Path('/usr/share/genesys-da/vosk-model-small-es-0.42').is_dir() else HOME / 'models/vosk-model-small-es-0.42'))
VOSK_LIB = Path(os.environ.get('GENESYS_VOSK_LIB', '/usr/lib/genesys-da/libvosk.so' if Path('/usr/lib/genesys-da/libvosk.so').is_file() else HOME / 'python/vosk/libvosk.so'))

LIGHT_CSS = b'''
window.genesys-da-window { background: #f6f4f3; color: #242124; }
.genesys-da-header { background: #300a24; padding: 18px 20px; }
.genesys-da-brand { color: #ffffff; font-size: 19px; font-weight: bold; }
.genesys-da-subtitle { color: #e4d3df; font-size: 11px; }
.genesys-da-badge { background: #77216f; color: white; border-radius: 18px; font-size: 17px; font-weight: bold; padding: 8px 13px; }
.genesys-da-status { background: #f1e9ed; color: #4a3543; padding: 8px 18px; font-size: 11px; }
.genesys-da-actions { padding: 10px 14px; background: #ffffff; border-bottom: 1px solid #e8e2e5; }
.genesys-da-chip { background: #f7f2f4; color: #4b3042; border: 1px solid #eadfe4; border-radius: 16px; padding: 5px 10px; }
.genesys-da-chip:hover { background: #efdee8; }
.genesys-da-history { background: #f6f4f3; }
.genesys-da-message { border-radius: 14px; padding: 11px 14px; }
.genesys-da-message-user { background: #77216f; color: #ffffff; }
.genesys-da-message-assistant { background: #ffffff; color: #292329; border: 1px solid #e8e2e5; }
.genesys-da-message-tool { background: #fff3e9; color: #33271f; border: 1px solid #f1d8c6; }
.genesys-da-message-error { background: #fff0ef; color: #8a1b18; border: 1px solid #edc9c7; }
.genesys-da-code { background: #f3eef1; color: #2a2028; border: 1px solid #e0d5dc; border-radius: 8px; padding: 8px 10px; }
.genesys-da-meta { color: #746870; font-size: 10px; padding: 3px 4px; }
.genesys-da-empty-title { color: #33252e; font-weight: bold; font-size: 18px; }
.genesys-da-empty-subtitle { color: #746870; font-size: 12px; }
.genesys-da-composer { padding: 12px 14px 14px; background: #ffffff; border-top: 1px solid #e8e2e5; }
.genesys-da-entry { border: 1px solid #d5cbd0; border-radius: 10px; background: #ffffff; padding: 6px; }
.genesys-da-entry text { background: #ffffff; color: #242124; }
.genesys-da-send { background: #e95420; color: #ffffff; border: 0; border-radius: 9px; font-weight: bold; padding: 9px 16px; }
.genesys-da-send:hover { background: #c94318; }
.genesys-da-voice { border-radius: 9px; padding: 8px 10px; }
.genesys-da-map { background: #ffffff; border-left: 1px solid #e8e2e5; }
.genesys-da-map-header { padding: 8px 10px; background: #f1e9ed; border-bottom: 1px solid #e8e2e5; }
.genesys-da-save-script { background: #f7f2f4; color: #4b3042; border: 1px solid #eadfe4; border-radius: 10px; padding: 4px 8px; font-size: 10px; }
'''

DARK_CSS = b'''
window.genesys-da-window { background: #1f1d1e; color: #f2eef0; }
.genesys-da-header { background: #2a0a22; padding: 18px 20px; }
.genesys-da-brand { color: #ffffff; font-size: 19px; font-weight: bold; }
.genesys-da-subtitle { color: #e4d3df; font-size: 11px; }
.genesys-da-badge { background: #8e2d86; color: white; border-radius: 18px; font-size: 17px; font-weight: bold; padding: 8px 13px; }
.genesys-da-status { background: #2c2529; color: #d9cdd4; padding: 8px 18px; font-size: 11px; }
.genesys-da-actions { padding: 10px 14px; background: #262224; border-bottom: 1px solid #3c3439; }
.genesys-da-chip { background: #332b30; color: #eadfe8; border: 1px solid #4a3d44; border-radius: 16px; padding: 5px 10px; }
.genesys-da-chip:hover { background: #43363d; }
.genesys-da-history { background: #1f1d1e; }
.genesys-da-message { border-radius: 14px; padding: 11px 14px; }
.genesys-da-message-user { background: #8e2d86; color: #ffffff; }
.genesys-da-message-assistant { background: #2a2729; color: #f2eef0; border: 1px solid #3c3439; }
.genesys-da-message-tool { background: #352a22; color: #f3ddc9; border: 1px solid #5a4432; }
.genesys-da-message-error { background: #3b2221; color: #ffb4ae; border: 1px solid #6d3836; }
.genesys-da-code { background: #171516; color: #e8e2e5; border: 1px solid #3c3439; border-radius: 8px; padding: 8px 10px; }
.genesys-da-meta { color: #b3a5ad; font-size: 10px; padding: 3px 4px; }
.genesys-da-empty-title { color: #f2eaf0; font-weight: bold; font-size: 18px; }
.genesys-da-empty-subtitle { color: #b3a5ad; font-size: 12px; }
.genesys-da-composer { padding: 12px 14px 14px; background: #262224; border-top: 1px solid #3c3439; }
.genesys-da-entry { border: 1px solid #4a3d44; border-radius: 10px; background: #1f1d1e; padding: 6px; }
.genesys-da-entry text { background: #1f1d1e; color: #f2eef0; }
.genesys-da-send { background: #e95420; color: #ffffff; border: 0; border-radius: 9px; font-weight: bold; padding: 9px 16px; }
.genesys-da-send:hover { background: #f06a3a; }
.genesys-da-voice { border-radius: 9px; padding: 8px 10px; }
.genesys-da-map { background: #1f1d1e; border-left: 1px solid #3c3439; }
.genesys-da-map-header { padding: 8px 10px; background: #2c2529; border-bottom: 1px solid #3c3439; }
.genesys-da-save-script { background: #332b30; color: #eadfe8; border: 1px solid #4a3d44; border-radius: 10px; padding: 4px 8px; font-size: 10px; }
'''


def theme_css(dark=False):
    return DARK_CSS if dark else LIGHT_CSS


def is_dark_theme(settings=None):
    if settings is None:
        settings = Gtk.Settings.get_default()
    if settings is None:
        return False
    try:
        if settings.get_property('gtk-application-prefer-dark-theme'):
            return True
        name = settings.get_property('gtk-theme-name') or ''
    except (AttributeError, TypeError):
        return False
    return 'dark' in name.lower() or 'oscuro' in name.lower()


def split_code(text):
    """Split fenced code blocks from prose so code keeps its own monospace style."""
    parts = []
    position = 0
    for match in re.finditer(r'```([^\n]*)\n(.*?)```', text, re.S):
        before = text[position:match.start()]
        if before.strip():
            parts.append((False, before.strip('\n'), ''))
        language = (match.group(1).strip().split() or [''])[0].lower()
        parts.append((True, match.group(2).strip('\n'), language))
        position = match.end()
    rest = text[position:]
    if rest.strip() or not parts:
        parts.append((False, rest.strip('\n'), ''))
    return parts


def navigate_history(history, index, draft, direction, current=''):
    """Shell-style Up/Down navigation while preserving the current draft."""
    if not history:
        return draft, None, draft
    if direction == 'up':
        if index is None:
            # The first Up press must keep whatever the user had typed so a
            # later Down can restore it.
            return history[-1], len(history) - 1, current
        new_index = max(0, index - 1)
        return history[new_index], new_index, draft
    if direction == 'down':
        if index is None:
            return draft, None, draft
        if index < len(history) - 1:
            new_index = index + 1
            return history[new_index], new_index, draft
        return draft, None, draft
    return draft, index, draft


def conversation_text(messages, title=''):
    """Full transcript for copying/exporting, not just the last message."""
    roles = {'user': 'Tú', 'assistant': 'Genesys Desktop Agent', 'tool': 'Herramienta', 'error': 'Aviso'}
    lines = []
    if title:
        lines.extend([title, ''])
    for message in messages:
        role = roles.get(message.get('role'), 'Genesys Desktop Agent')
        stamp = message.get('timestamp', '')
        try:
            from datetime import datetime
            stamp = datetime.fromisoformat(stamp).astimezone().strftime('%d/%m/%Y %H:%M')
        except (ValueError, TypeError):
            stamp = ''
        lines.append(f'[{role}{" · " + stamp if stamp else ""}]')
        lines.append(str(message.get('text', '')))
        lines.append('')
    return '\n'.join(lines).strip() + '\n'


def process_is_genesys(pid):
    """Avoid signalling an unrelated process if a stale PID was reused."""
    try:
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return False
    command = cmdline.replace(b'\0', b' ').decode('utf-8', errors='replace')
    return 'genesys_da.py' in command or '/genesys-da-voz' in command


def indicator(menu):
    lib = ctypes.CDLL('libayatana-appindicator3.so.1')
    lib.app_indicator_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.app_indicator_new.restype = ctypes.c_void_p
    lib.app_indicator_set_status.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.app_indicator_set_menu.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.app_indicator_set_label.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.app_indicator_set_title.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    capsule_pointer.restype = ctypes.c_void_p
    obj = lib.app_indicator_new(b'genesys-da-voice', b'audio-input-microphone-symbolic', 0)
    if not obj:
        raise RuntimeError('No se pudo crear el indicador de Genesys Desktop Agent')
    lib.app_indicator_set_menu(obj, capsule_pointer(menu.__gpointer__, None))
    lib.app_indicator_set_title(obj, b'Genesys Desktop Agent')
    lib.app_indicator_set_label(obj, b'Genesys Desktop Agent', b'Genesys Desktop Agent')
    lib.app_indicator_set_status(obj, 1)
    return lib, obj


def label(text, style=None, xalign=0):
    widget = Gtk.Label(label=text)
    widget.set_xalign(xalign)
    if style:
        widget.get_style_context().add_class(style)
    return widget


class GenesysDesktopAgent:
    def __init__(self):
        self.process = None
        self.backend = choose_backend()
        self.recording = None
        self.ready = False
        self.failed = False
        self.busy = False
        self.pending = None
        self.in_flight = None
        self.followup = None
        self.project_loaded = False
        self.project_root = None
        self.cancel_event = None
        self.tool_thread = None
        self.agent_thread = None
        self.pending_agent = False
        self.pending_code = False
        self.context_size = None
        self.backend_lock = threading.Lock()
        self.plan_lock = threading.Lock()
        self.plan_id = None
        self.plan_event = None
        self.plan_result = None
        self.spoken_input = False
        self.downloading = False
        self.download_cancelled = False
        self.title_pending = set()
        self.title_requests = {}
        self.title_deferred = {}
        self.input_index = None
        self.input_draft = ''
        self.last_message_id = None
        self.pending_id = None
        self.map_visible = False
        self.map_webview = None
        self.map_unavailable = False
        self.map_place = None
        self.cuda_offered = False
        self.store_error = None
        try:
            self.store = ConversationStore(HOME / 'conversations')
        except (OSError, ValueError, AttributeError, KeyError, json.JSONDecodeError) as exc:
            self.store = None
            self.store_error = str(exc)

        self.css_provider = Gtk.CssProvider()
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), self.css_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.apply_theme()
        settings = Gtk.Settings.get_default()
        if settings:
            settings.connect('notify::gtk-theme-name', self.apply_theme)
            settings.connect('notify::gtk-application-prefer-dark-theme', self.apply_theme)
        self._build_window()
        self._build_indicator()
        if self.store:
            for message in self.store.messages:
                self._render_message(message)
        if self.store_error:
            self.set_status('No se puede abrir el historial. No se ha modificado: ' + self.store_error)
        else:
            self.set_status('Preparando el modelo local… Las herramientas del equipo ya están disponibles.')
        self._update_actions()
        threading.Thread(target=self.start_backend, daemon=True).start()
        GLib.timeout_add(2000, self._maybe_offer_cuda)

    def apply_theme(self, *_):
        self.css_provider.load_from_data(theme_css(is_dark_theme()))
        return False

    def _build_window(self):
        self.window = Gtk.Window(title='Genesys Desktop Agent')
        self.window.get_style_context().add_class('genesys-da-window')
        self.window.set_default_size(540, 720)
        self.window.set_size_request(400, 460)
        self.window.connect('delete-event', self._hide_window)
        outer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        self.window.add(outer)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        outer.pack_start(root, True, True, 0)
        self.map_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.map_panel.get_style_context().add_class('genesys-da-map')
        self.map_panel.set_size_request(430, -1)
        map_header = Gtk.Box(spacing=8)
        map_header.get_style_context().add_class('genesys-da-map-header')
        self.map_title = label('Mapa', 'genesys-da-meta')
        self.map_title.set_ellipsize(Pango.EllipsizeMode.END)
        map_header.pack_start(self.map_title, True, True, 0)
        map_close = Gtk.Button(label='✕')
        map_close.set_tooltip_text('Cerrar el mapa')
        map_close.connect('clicked', self._hide_map)
        map_header.pack_end(map_close, False, False, 0)
        self.map_panel.pack_start(map_header, False, False, 0)
        self.map_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.map_content.set_hexpand(True)
        self.map_content.set_vexpand(True)
        self.map_error = label('WebKit2GTK no está disponible. Instala gir1.2-webkit2-4.1.', 'genesys-da-meta')
        self.map_error.set_line_wrap(True)
        self.map_error.set_selectable(True)
        self.map_content.pack_start(self.map_error, False, False, 0)
        self.map_panel.pack_start(self.map_content, True, True, 0)
        outer.pack_end(self.map_panel, False, False, 0)
        self.map_panel.hide()

        header = Gtk.Box(spacing=12)
        header.get_style_context().add_class('genesys-da-header')
        root.pack_start(header, False, False, 0)
        mark = label('G', 'genesys-da-badge', 0.5)
        header.pack_start(mark, False, False, 0)
        heading = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        heading.pack_start(label('Genesys Desktop Agent', 'genesys-da-brand'), False, False, 0)
        self.conversation_label = label(self.store.title if self.store else 'Nueva conversación',
                                        'genesys-da-subtitle')
        self.conversation_label.set_ellipsize(Pango.EllipsizeMode.END)
        self.conversation_label.set_max_width_chars(32)
        heading.pack_start(self.conversation_label, False, False, 0)
        header.pack_start(heading, True, True, 0)
        self.speech_button = Gtk.ToggleButton(label='🔊 Voz')
        self.speech_button.set_active(True)
        self.speech_button.set_tooltip_text('Activar o desactivar las respuestas habladas')
        header.pack_end(self.speech_button, False, False, 0)
        self.help_button = Gtk.Button(label='?')
        self.help_button.set_tooltip_text('Ver las herramientas disponibles')
        self.help_button.connect('clicked', self.help)
        header.pack_end(self.help_button, False, False, 0)
        self.agent_button = Gtk.ToggleButton(label='🛠')
        self.agent_button.set_tooltip_text('Modo agente: el modelo elige herramientas para tareas complejas')
        header.pack_end(self.agent_button, False, False, 0)
        self.settings_button = Gtk.Button(label='⚙')
        self.settings_button.set_tooltip_text('Configuración: procesar en CPU o en GPU NVIDIA')
        self.settings_button.connect('clicked', self.settings)
        header.pack_end(self.settings_button, False, False, 0)
        self.conversations_button = Gtk.Button(label='☰')
        self.conversations_button.set_tooltip_text('Conversaciones guardadas')
        self.conversations_button.connect('clicked', self.conversations)
        header.pack_end(self.conversations_button, False, False, 0)
        self.copy_button = Gtk.Button(label='⧉')
        self.copy_button.set_tooltip_text('Copiar toda la conversación')
        self.copy_button.connect('clicked', self.copy_conversation)
        header.pack_end(self.copy_button, False, False, 0)

        status_row = Gtk.Box(spacing=8)
        self.status_label = label('Iniciando…', 'genesys-da-status')
        self.status_label.set_line_wrap(True)
        status_row.pack_start(self.status_label, True, True, 0)
        self.metrics_label = label('Contexto: — · tok/s: —', 'genesys-da-meta')
        self.metrics_label.set_xalign(1)
        status_row.pack_end(self.metrics_label, False, False, 0)
        root.pack_start(status_row, False, False, 0)
        actions = Gtk.Box(spacing=6)
        actions.get_style_context().add_class('genesys-da-actions')
        root.pack_start(actions, False, False, 0)
        self.tool_buttons = []
        for title, text in [('🌡 Temperatura', '¿Qué temperatura tiene mi ordenador?'),
                            ('Memoria', '¿Cuánta memoria RAM tengo disponible?'),
                            ('Disco', '¿Cuánto espacio libre hay en mi disco?'),
                            ('CPU', '¿Qué procesador tengo?'),
                            ('Red', '¿Cuál es mi dirección IP local?'),
                            ('Hora', '¿Qué hora es?')]:
            button = Gtk.Button(label=title)
            button.get_style_context().add_class('genesys-da-chip')
            button.connect('clicked', lambda _button, question=text: self.submit_text(question, force_fast=True))
            actions.pack_start(button, False, False, 0)
            self.tool_buttons.append(button)
        self.project_button = Gtk.Button(label='Proyecto')
        self.project_button.get_style_context().add_class('genesys-da-chip')
        self.project_button.connect('clicked', self.project)
        actions.pack_end(self.project_button, False, False, 0)
        self.restart_button = Gtk.Button(label='Reintentar motor')
        self.restart_button.set_no_show_all(True)
        self.restart_button.set_tooltip_text('Vuelve a iniciar el motor local sin perder el historial')
        self.restart_button.connect('clicked', self._restart_backend)
        actions.pack_end(self.restart_button, False, False, 0)
        self.cancel_button = Gtk.Button(label='Cancelar tarea')
        self.cancel_button.set_no_show_all(True)
        self.cancel_button.connect('clicked', self._cancel_tool)
        actions.pack_end(self.cancel_button, False, False, 0)

        self.scroll = Gtk.ScrolledWindow()
        self.scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.scroll.get_style_context().add_class('genesys-da-history')
        root.pack_start(self.scroll, True, True, 0)
        self.messages_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.messages_box.set_margin_top(18)
        self.messages_box.set_margin_bottom(18)
        self.messages_box.set_margin_start(18)
        self.messages_box.set_margin_end(18)
        self.scroll.add(self.messages_box)
        self.empty_box = self._make_empty_state()
        self.messages_box.pack_start(self.empty_box, False, False, 0)

        composer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        composer.get_style_context().add_class('genesys-da-composer')
        root.pack_end(composer, False, False, 0)
        entry_row = Gtk.Box(spacing=8)
        composer.pack_start(entry_row, False, False, 0)
        self.input = Gtk.TextView()
        self.input.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.input.set_size_request(-1, 56)
        self.input.set_tooltip_text('Escribe un mensaje. Intro para enviar; Mayús+Intro para nueva línea.')
        self.input.get_style_context().add_class('genesys-da-entry')
        self.input.connect('key-press-event', self._input_key)
        entry_row.pack_start(self.input, True, True, 0)
        self.send_button = Gtk.Button(label='Enviar')
        self.send_button.get_style_context().add_class('genesys-da-send')
        self.send_button.connect('clicked', self._send_from_input)
        entry_row.pack_end(self.send_button, False, False, 0)
        bottom = Gtk.Box(spacing=8)
        composer.pack_start(bottom, False, False, 0)
        self.voice_button = Gtk.Button(label='🎙 Hablar')
        self.voice_button.get_style_context().add_class('genesys-da-voice')
        self.voice_button.connect('clicked', self.toggle_voice)
        bottom.pack_start(self.voice_button, False, False, 0)
        hint = label('Intro para enviar · Mayús+Intro para una línea nueva', 'genesys-da-meta')
        bottom.pack_end(hint, False, False, 0)
        self.window.show_all()
        self.map_panel.hide()

    def _make_empty_state(self):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(80)
        box.pack_start(label('Hola, soy Genesys Desktop Agent', 'genesys-da-empty-title', 0.5), False, False, 0)
        welcome = label('Pregunta por temperatura, memoria, disco, CPU o red.\n'
                        'Activa 🛠 para tareas con archivos, comandos o web. '
                        'Escribe «ayuda» para ver todo.', 'genesys-da-empty-subtitle', 0.5)
        welcome.set_line_wrap(True)
        box.pack_start(welcome, False, False, 0)
        return box

    def _reload_messages(self):
        self.input_index = None
        self.input_draft = ''
        for child in self.messages_box.get_children():
            child.destroy()
        self.empty_box = self._make_empty_state()
        if self.store and self.store.messages:
            for message in self.store.messages:
                self._render_message(message)
        else:
            self.messages_box.pack_start(self.empty_box, False, False, 0)
            self.empty_box.show_all()
        self._update_conversation_label()
        GLib.idle_add(self._scroll_bottom)
        return False

    def _update_conversation_label(self):
        if self.store and getattr(self, 'conversation_label', None) is not None:
            self.conversation_label.set_text(self.store.title)
            self.conversation_label.set_tooltip_text(self.store.title)
        return False

    def _build_indicator(self):
        self.menu = Gtk.Menu()
        self.menu_status = Gtk.MenuItem(label='Iniciando Genesys Desktop Agent…')
        self.menu_status.set_sensitive(False)
        self.menu.append(self.menu_status)
        for title, action in [('Abrir chat', self.open_chat),
                              ('Nueva conversación', self._new_conversation),
                              ('Conversaciones', self.conversations),
                              ('Copiar conversación', self.copy_conversation),
                              ('Herramientas', self.help), ('Configuración', self.settings),
                              ('Hablar', self.toggle_voice), ('Abrir proyecto', self.project),
                              ('Salir', self.quit)]:
            item = Gtk.MenuItem(label=title)
            item.connect('activate', action)
            self.menu.append(item)
        self.menu.show_all()
        self.indicator = indicator(self.menu)
        # Ubuntu's AppIndicator extension opens a D-Bus menu on a primary
        # click. Its root "opened" event lets the same click reveal the chat.
        self.panel_bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.panel_filter = self.panel_bus.add_filter(self._panel_message, None)

    def _panel_message(self, _connection, message, incoming, _data):
        if (incoming and message.get_interface() == 'com.canonical.dbusmenu'
                and message.get_member() == 'Event'
                and (message.get_path() or '').endswith('/genesys_da_voice/Menu')):
            try:
                arguments = message.get_body().unpack()
                if arguments[0] == 0 and arguments[1] == 'opened':
                    GLib.idle_add(self.open_chat)
            except (AttributeError, IndexError, TypeError):
                pass
        return message

    def _hide_window(self, window, _event):
        window.hide()
        return True

    def open_chat(self, *_):
        self.window.show_all()
        if not self.map_visible:
            self.map_panel.hide()
        elif self.map_webview is not None:
            self.map_error.hide()
        if self.store and self.store.messages and getattr(self, 'empty_box', None) is not None:
            self.empty_box.hide()
        self.window.present()
        self.input.grab_focus()
        if not getattr(self, 'cuda_offered', False):
            GLib.idle_add(self._maybe_offer_cuda)
        return False

    def _ensure_map_widget(self):
        if self.map_webview is not None:
            return True
        if self.map_unavailable:
            return False
        module = webkit_module()
        if module is None:
            self.map_unavailable = True
            self.map_error.set_text(
                'WebKit2GTK no está disponible. Instala el paquete '
                'gir1.2-webkit2-4.1 para ver mapas dentro del chat.')
            self.map_error.show()
            return False
        try:
            view = module.WebView()
            view.set_hexpand(True)
            view.set_vexpand(True)
            view.connect('load-failed', self._map_load_failed)
            settings = view.get_settings()
            if settings is not None:
                settings.set_enable_javascript(True)
            self.map_content.pack_start(view, True, True, 0)
            view.show()
            self.map_webview = view
            self.map_error.hide()
            return True
        except Exception as exc:
            self.map_unavailable = True
            self.map_error.set_text(f'No se pudo iniciar WebKit: {exc}')
            self.map_error.show()
            return False

    def _show_map(self, place):
        place = str(place or '').strip()
        if not place:
            return
        self.open_chat()
        self.map_place = place
        self._ensure_map_widget()
        provider = read_map_provider()
        provider_name = MAP_PROVIDERS.get(provider, provider)
        self.map_title.set_text(f'Mapa: {place} · {provider_name}')
        if self.map_webview is not None:
            self.map_error.hide()
            if provider == 'google':
                self.map_webview.load_html(google_map_html(place), 'file:///')
            else:
                self.map_webview.load_uri(map_url(place, provider))
        else:
            self.map_error.show()
        self.map_visible = True
        self.map_panel.show_all()
        if self.map_webview is not None:
            self.map_error.hide()
        width, height = self.window.get_size()
        self.window.resize(max(width, 1050), max(height, 720))
        self.set_status(f'Mapa de {place} · {provider_name}')
        return False

    def _hide_map(self, *_):
        self.map_visible = False
        self.map_panel.hide()
        self.set_status('Mapa cerrado')
        return False

    def _map_load_failed(self, _view, _event, _uri, error):
        message = getattr(error, 'message', None) or str(error)
        self.set_status('No se pudo cargar el mapa: ' + message)
        return False

    def help(self, *_):
        self.open_chat()
        self.submit_text('¿Qué herramientas tienes?', force_fast=True)
        return False

    def copy_conversation(self, *_):
        if not self.store or not self.store.messages:
            self.set_status('No hay mensajes que copiar')
            return False
        text = conversation_text(self.store.messages, self.store.title)
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        if clipboard is not None:
            clipboard.set_text(text, -1)
            clipboard.store()
            self.set_status(f'Conversación copiada: {len(self.store.messages)} mensajes')
        else:
            self.set_status('No se pudo acceder al portapapeles')
        return False

    def conversations(self, *_):
        self.open_chat()
        chosen = {'id': None, 'new': False}
        dialog = Gtk.Dialog(title='Conversaciones', parent=self.window, modal=True)
        dialog.add_buttons('Cerrar', Gtk.ResponseType.CLOSE)
        box = dialog.get_content_area()
        box.set_spacing(6)
        box.set_margin_top(14)
        box.set_margin_bottom(14)
        box.set_margin_start(16)
        box.set_margin_end(16)

        def choose(conversation_id):
            chosen['id'] = conversation_id
            dialog.response(Gtk.ResponseType.OK)

        def create():
            chosen['new'] = True
            dialog.response(Gtk.ResponseType.OK)

        for item in (self.store.list() if self.store else []):
            stamp = item.get('updated') or item.get('created') or ''
            try:
                from datetime import datetime
                stamp = datetime.fromisoformat(stamp).astimezone().strftime('%d/%m/%Y %H:%M')
            except (ValueError, TypeError):
                stamp = ''
            text = f"{item['title']}\n{stamp} · {item['message_count']} mensajes"
            button = Gtk.Button(label=text)
            button.connect('clicked', lambda _b, cid=item['id']: choose(cid))
            box.pack_start(button, False, False, 0)
        new_button = Gtk.Button(label='Nueva conversación')
        new_button.connect('clicked', lambda _b: create())
        box.pack_start(new_button, False, False, 0)
        dialog.show_all()
        dialog.run()
        dialog.destroy()
        if chosen['new']:
            self._new_conversation()
        elif chosen['id']:
            self._open_conversation(chosen['id'])
        return False

    def _open_conversation(self, conversation_id):
        if self.busy or self.recording:
            self.set_status('Espera a que termine la tarea actual para cambiar de conversación.')
            return
        item = self.store.select(conversation_id) if self.store else None
        if item:
            self._reload_messages()
            self.set_status('Conversación abierta: ' + item.get('title', ''))

    def _new_conversation(self, *_):
        if self.busy or self.recording:
            self.set_status('Espera a que termine la tarea actual para crear otra conversación.')
            return
        if self.store:
            self.store.new()
            self._reload_messages()
            self.set_status('Nueva conversación')

    def _maybe_offer_cuda(self):
        if getattr(self, 'cuda_offered', False):
            return False
        if os.environ.get('GENESYS_CUDA_PROMPT') == '0':
            self.cuda_offered = True
            return False
        if cuda_prompt_declined():
            self.cuda_offered = True
            return False
        if Gtk.grab_get_current() is not None:
            return False
        if not nvidia_info() or not cuda_backend():
            self.cuda_offered = True
            return False
        missing = missing_cuda_libraries()
        if not missing:
            self.cuda_offered = True
            return False
        if not self.window.get_visible():
            return False
        self.cuda_offered = True
        self._offer_cuda_install(missing)
        return False

    def _offer_cuda_install(self, missing):
        self.cuda_offered = True
        argv = cuda_install_argv(missing)
        info = nvidia_info()
        lines = [f'GPU: {info}' if info else 'GPU NVIDIA detectada',
                 'Bibliotecas CUDA que faltan: ' + ', '.join(
                     f'{soname} ({package})' for soname, package, _ in missing)]
        if argv is None:
            packages = sorted({package for _, package, installable in missing if installable})
            lines.append('No se puede instalar automáticamente. ' +
                         (f'Ejecuta: sudo apt install {" ".join(packages)}'
                          if packages else
                          'Instala las bibliotecas CUDA con tu gestor de paquetes.'))
        else:
            lines.append('Se ejecutará:\n' + shlex.join(argv))
        self.open_chat()
        dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                   buttons=Gtk.ButtonsType.NONE,
                                   text='Se ha detectado una GPU NVIDIA')
        dialog.format_secondary_text(
            '\n\n'.join(lines) + '\n\n¿Quieres instalar las bibliotecas CUDA ahora?')
        dialog.add_buttons('Ahora no', Gtk.ResponseType.CANCEL,
                           'Instalar CUDA', Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK or argv is None:
            try:
                write_cuda_prompt('declined')
            except OSError:
                pass
            return False
        self.set_status('Instalando bibliotecas CUDA… Se pedirá la contraseña de administrador.')
        threading.Thread(target=self._install_cuda, args=(argv,), daemon=True).start()
        return False

    def _install_cuda(self, argv):
        try:
            result = subprocess.run(argv, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=900)
            missing = missing_cuda_libraries()
            ok = result.returncode == 0 and not missing
            output = (result.stdout or '').strip()
            message = ('Bibliotecas CUDA instaladas correctamente.' if ok else
                       'No se pudieron instalar todas las bibliotecas CUDA.')
            if not ok and output:
                message += '\n\n' + output[-1500:]
        except (OSError, subprocess.SubprocessError) as exc:
            ok = False
            message = f'No se pudo ejecutar la instalación: {exc}'
        GLib.idle_add(self._finish_cuda_install, ok, message)

    def _finish_cuda_install(self, ok, message):
        try:
            write_cuda_prompt('installed' if ok else 'failed')
        except OSError:
            pass
        dialog = Gtk.MessageDialog(parent=self.window,
                                   message_type=Gtk.MessageType.INFO
                                   if ok else Gtk.MessageType.WARNING,
                                   buttons=Gtk.ButtonsType.OK,
                                   text='CUDA instalado' if ok else 'Instalación de CUDA')
        dialog.format_secondary_text(message)
        dialog.run()
        dialog.destroy()
        if ok:
            self.set_status('Bibliotecas CUDA instaladas. Activando GPU…')
            self._apply_backend_mode('cuda')
        else:
            self.set_status('No se pudieron instalar las bibliotecas CUDA.')
        return False

    def settings(self, *_):
        self.open_chat()
        info = nvidia_info()
        cuda = cuda_backend()
        current = read_backend_mode()
        config = read_config()
        models = load_models_catalog()
        current_model = current_model_id(models, config)
        current_name = config.get('model', {}).get('name') if isinstance(config.get('model'), dict) else ''
        dialog = Gtk.Dialog(title='Configuración de Genesys Desktop Agent', parent=self.window, modal=True)
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Guardar', Gtk.ResponseType.OK)
        box = dialog.get_content_area()
        box.set_spacing(10)
        box.set_margin_top(16)
        box.set_margin_bottom(16)
        box.set_margin_start(18)
        box.set_margin_end(18)
        box.pack_start(label('Modelo de lenguaje', 'genesys-da-empty-title'), False, False, 0)
        model_combo = None
        if models:
            model_combo = Gtk.ComboBoxText()
            ordered = sorted(models, key=lambda entry: (int(entry.get('size_mb') or 0),
                                                        str(entry.get('name') or '')))
            if current_model is None:
                model_combo.append('', f'Actual: {current_name or "personalizado"} (fuera del catálogo)')
            for entry in ordered:
                installed = model_installed(entry, config)
                status = 'instalado' if installed else f"descarga ~{entry.get('size_mb', 0)} MB"
                model_combo.append(entry['id'], f"{entry['name']} · {status}")
            model_combo.set_active_id(current_model or '')
            box.pack_start(model_combo, False, False, 0)
            model_detail = label('', 'genesys-da-meta')
            model_detail.set_line_wrap(True)
            box.pack_start(model_detail, False, False, 0)

            def update_model_detail(*_):
                entry = next((item for item in models
                              if item.get('id') == model_combo.get_active_id()), None)
                if entry is None:
                    model_detail.set_text('Modelo actual no incluido en el catálogo.')
                    return
                installed = model_installed(entry, config)
                model_detail.set_text(
                    f"{entry.get('description', '')}\n"
                    f"Tamaño: ~{entry.get('size_mb', 0)} MB · "
                    f"Contexto recomendado: {entry.get('n_ctx_recommended', 4096)} · "
                    f"{'Instalado' if installed else 'Se descargará al reiniciar el motor'}")
            model_combo.connect('changed', update_model_detail)
            update_model_detail()
            model_note = label(
                'Cambiar de modelo reinicia el motor. Los modelos grandes pueden no caber '
                'en la RAM o en la VRAM de la GPU; el tamaño se muestra en la lista.',
                'genesys-da-meta')
            model_note.set_line_wrap(True)
            box.pack_start(model_note, False, False, 0)
        else:
            missing = label('No se encontró models_catalog.json; reinstala Genesys Desktop Agent.', 'genesys-da-meta')
            missing.set_line_wrap(True)
            box.pack_start(missing, False, False, 0)
        box.pack_start(label('Procesamiento', 'genesys-da-empty-title'), False, False, 0)
        detail = label(f'GPU detectada: {info}' if info else 'No se detecta una GPU NVIDIA.', 'genesys-da-meta')
        detail.set_line_wrap(True)
        box.pack_start(detail, False, False, 0)
        cpu = Gtk.RadioButton.new_with_label(None, 'CPU (siempre disponible)')
        gpu = Gtk.RadioButton.new_with_label_from_widget(cpu, 'GPU NVIDIA (CUDA)')
        box.pack_start(cpu, False, False, 0)
        box.pack_start(gpu, False, False, 0)
        missing = missing_cuda_libraries() if info else []
        available = bool(info and cuda and not missing)
        if not available:
            gpu.set_sensitive(False)
            if info and missing:
                names = ', '.join(package for _, package, _ in missing)
                reason = f'Faltan bibliotecas CUDA: {names}. Usa «Instalar CUDA».'
            elif info:
                reason = 'Falta el backend CUDA en este paquete.'
            else:
                reason = 'No hay GPU NVIDIA disponible.'
            note = label(reason, 'genesys-da-meta')
            note.set_line_wrap(True)
            box.pack_start(note, False, False, 0)
            if info and cuda and cuda_install_argv(missing):
                dialog.add_button('Instalar CUDA', Gtk.ResponseType.APPLY)
            elif info and missing:
                packages = sorted({package for _, package, installable in missing
                                   if installable})
                if packages:
                    command = label('sudo apt install ' + ' '.join(packages), 'genesys-da-meta')
                    command.set_selectable(True)
                    box.pack_start(command, False, False, 0)
        else:
            box.pack_start(label(f'Backend GPU: {cuda.name}', 'genesys-da-meta'), False, False, 0)
        if current == 'cuda' and available:
            gpu.set_active(True)
        else:
            cpu.set_active(True)
        advanced = Gtk.Expander(label='Inferencia: contexto, lote y capas GPU')
        grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        model_config = config.get('model', {})
        desktop_config = config.get('genesys_da_inference', {})
        controls = []
        for row, (title, low, high, value) in enumerate((
                ('Contexto (tokens)', 128, 1048576, model_config.get('n_ctx', 4096)),
                ('Lote de entrada', 1, 2048, desktop_config.get('n_batch', min(2048, model_config.get('n_ctx', 4096)))),
                ('Capas GPU solicitadas', 0, 999, model_config.get('n_gpu_layers', 999)))):
            control = Gtk.SpinButton.new_with_range(low, high, 1)
            control.set_value(value)
            grid.attach(label(title, 'genesys-da-meta'), 0, row, 1, 1)
            grid.attach(control, 1, row, 1, 1)
            controls.append(control)
        explanation = label('Se aplican al reiniciar. En CPU se usan 0 capas GPU. '
                            'Las variables MODEL_CTX, ATEN_N_BATCH y GENESYS_N_GPU_LAYERS '
                            'del entorno tienen prioridad. Un contexto mayor requiere más memoria.', 'genesys-da-meta')
        explanation.set_line_wrap(True)
        grid.attach(explanation, 0, 3, 2, 1)
        advanced.add(grid)
        box.pack_start(advanced, False, False, 0)
        box.pack_start(label('Mapas', 'genesys-da-empty-title'), False, False, 0)
        map_note = label(
            'Proveedor del mapa incrustado. OpenStreetMap no necesita clave; '
            'Google Maps usa su página de mapas. La elección se guarda y se aplica al siguiente mapa.',
            'genesys-da-meta')
        map_note.set_line_wrap(True)
        box.pack_start(map_note, False, False, 0)
        provider = Gtk.ComboBoxText()
        provider.append('osm', 'OpenStreetMap')
        provider.append('google', 'Google Maps')
        provider.set_active_id(read_map_provider())
        box.pack_start(provider, False, False, 0)
        dialog.show_all()
        response = dialog.run()
        if response == Gtk.ResponseType.APPLY:
            dialog.destroy()
            self._offer_cuda_install(missing)
            return False
        mode = 'cuda' if gpu.get_active() else 'cpu'
        provider_id = provider.get_active_id() or 'osm'
        selected_model = model_combo.get_active_id() if model_combo is not None else None
        inference_values = [control.get_value_as_int() for control in controls]
        dialog.destroy()
        if response == Gtk.ResponseType.OK:
            if self.busy:
                self.set_status('Espera a que termine la tarea actual para cambiar la configuración.')
                return False
            try:
                validate_inference_settings(*inference_values)
            except ValueError as exc:
                self.set_status(str(exc))
                return False
            try:
                write_map_provider(provider_id)
            except OSError as exc:
                self.set_status('No se pudo guardar el proveedor de mapas: ' + str(exc))
            model_changed = False
            if selected_model:
                try:
                    model_changed = apply_model(selected_model, models, config)
                except (OSError, ValueError) as exc:
                    self.set_status('No se pudo guardar el modelo: ' + str(exc))
                    return False
            try:
                model_changed = apply_inference_settings(config, *inference_values) or model_changed
            except (OSError, ValueError) as exc:
                self.set_status('No se pudo guardar la inferencia: ' + str(exc))
                return False
            restarted = self._apply_backend_mode(mode)
            if model_changed and not restarted:
                self._restart_engine()
            if self.map_visible and self.map_place:
                self._show_map(self.map_place)
        return False

    def _apply_backend_mode(self, mode):
        if self.busy:
            self.set_status('Espera a que termine la tarea actual para cambiar de procesador.')
            return False
        if mode == 'cuda' and (not cuda_backend() or not nvidia_info()
                               or missing_cuda_libraries()):
            self.set_status('No se pudo activar GPU: falta NVIDIA, el backend o las bibliotecas CUDA.')
            return False
        try:
            write_backend_mode(mode)
        except OSError as exc:
            self.set_status('No se pudo guardar la configuración: ' + str(exc))
            return False
        previous = self.backend
        self.backend = choose_backend()
        if mode == 'cuda' and ('cuda' not in self.backend.name or missing_cuda_libraries()):
            try:
                write_backend_mode('cpu')
            except OSError:
                pass
            self.backend = cpu_backend()
            self.set_status('No se pudo activar GPU: falta NVIDIA, el backend o las bibliotecas CUDA.')
            return False
        if self.backend == previous:
            self.set_status('Procesamiento: ' + ('GPU NVIDIA' if mode == 'cuda' else 'CPU'))
            return False
        self._restart_engine()
        return True

    def _restart_engine(self):
        if self.process and self.process.poll() is None:
            try:
                self._write_backend({'action': 'quit'})
            except (OSError, RuntimeError, ValueError):
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        self.process = None
        self.ready = False
        self.failed = False
        self.busy = False
        self.in_flight = None
        self.pending = None
        self.pending_agent = False
        self.pending_code = False
        self.title_pending.clear()
        self.title_requests.clear()
        self.title_deferred.clear()
        self.downloading = False
        self.download_cancelled = False
        with self.plan_lock:
            if self.plan_event is not None:
                self.plan_result = None
                self.plan_event.set()
            self.plan_event = None
            self.plan_id = None
        self.set_status('Reiniciando el motor en GPU NVIDIA…' if 'cuda' in self.backend.name
                        else 'Reiniciando el motor en CPU…')
        self._update_actions()
        threading.Thread(target=self.start_backend, daemon=True).start()

    def toggle_chat(self):
        if self.window.get_visible():
            self.window.hide()
        else:
            self.open_chat()
        return True  # Keep the GLib signal handler installed.

    def _user_history(self):
        if not self.store:
            return []
        return [message.get('text', '') for message in self.store.messages
                if message.get('role') == 'user' and isinstance(message.get('text'), str)]

    def _set_input_text(self, text):
        buffer = self.input.get_buffer()
        buffer.set_text(text)
        buffer.place_cursor(buffer.get_end_iter())

    def _input_key(self, _widget, event):
        if event.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not (event.state & Gdk.ModifierType.SHIFT_MASK):
            self._send_from_input(None)
            return True
        if event.keyval == Gdk.KEY_Up:
            history = self._user_history()
            if not history:
                return False
            buffer = self.input.get_buffer()
            current = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)
            insert = buffer.get_iter_at_mark(buffer.get_insert())
            if current.strip() and insert.get_line() > 0:
                return False
            text, index, draft = navigate_history(history, self.input_index, self.input_draft, 'up', current)
            self.input_index, self.input_draft = index, draft
            self._set_input_text(text)
            return True
        if event.keyval == Gdk.KEY_Down and self.input_index is not None:
            text, index, draft = navigate_history(
                self._user_history(), self.input_index, self.input_draft, 'down')
            self.input_index, self.input_draft = index, draft
            self._set_input_text(text)
            return True
        if self.input_index is not None:
            self.input_index = None
            self.input_draft = ''
        return False

    def _send_from_input(self, _button):
        buffer = self.input.get_buffer()
        text = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()
        if text and self.submit_text(text):
            buffer.set_text('')
            self.input_index = None
            self.input_draft = ''

    def _update_actions(self):
        allowed = not self.busy and self.recording is None and self.store is not None
        waiting = self.in_flight == 'chat' and not self.ready and self.recording is None
        local_allowed = allowed or (waiting and self.store is not None)
        self.send_button.set_sensitive(local_allowed)
        self.project_button.set_sensitive(allowed)
        for button in self.tool_buttons:
            button.set_sensitive(local_allowed)
        self.voice_button.set_sensitive((not self.busy and self.store is not None) or self.recording is not None)
        if self.in_flight in ('project_tests', 'agent') or self.downloading:
            self.cancel_button.show()
        else:
            self.cancel_button.hide()
        if self.failed:
            self.restart_button.show()
        else:
            self.restart_button.hide()

    def set_status(self, text):
        self.status_label.set_text(text)
        self.menu_status.set_label(text[:100])
        return False

    def update_metrics(self, usage=None, n_ctx=None):
        if n_ctx:
            self.context_size = n_ctx
        if isinstance(usage, dict) and usage:
            if usage.get('n_ctx'):
                self.context_size = usage['n_ctx']
            try:
                tps = float(usage.get('tokens_per_second') or 0)
            except (TypeError, ValueError):
                tps = 0.0
            try:
                completion = int(usage.get('completion_tokens') or 0)
            except (TypeError, ValueError):
                completion = 0
            try:
                prompt = int(usage.get('prompt_tokens') or 0)
            except (TypeError, ValueError):
                prompt = 0
            self.metrics_label.set_text(
                f'Contexto: {self.context_size or "—"} · {tps:.1f} tok/s · '
                f'{completion} tok ({prompt} prompt)')
        else:
            self.metrics_label.set_text(f'Contexto: {self.context_size or "—"} · tok/s: —')
        return False

    def _render_message(self, message):
        self.empty_box.hide()
        role = message.get('role', 'assistant')
        row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        row.set_halign(Gtk.Align.END if role == 'user' else Gtk.Align.START)
        row.set_size_request(-1, -1)
        title = {'user': 'Tú', 'assistant': 'Genesys Desktop Agent', 'tool': 'Herramienta', 'error': 'Aviso'}.get(role, 'Genesys Desktop Agent')
        stamp = message.get('timestamp', '')
        try:
            from datetime import datetime
            stamp = datetime.fromisoformat(stamp).astimezone().strftime('%H:%M')
        except (ValueError, TypeError):
            stamp = ''
        meta = label(title + (' · ' + stamp if stamp else ''), 'genesys-da-meta', 1 if role == 'user' else 0)
        row.pack_start(meta, False, False, 0)
        bubble = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        bubble.get_style_context().add_class('genesys-da-message')
        bubble.get_style_context().add_class('genesys-da-message-' + (role if role in ('user', 'assistant', 'tool', 'error') else 'assistant'))
        for is_code, chunk, language in split_code(message.get('text', '')):
            body = Gtk.Label(label=chunk)
            body.set_selectable(True)
            if is_code:
                body.set_xalign(0)
                body.get_style_context().add_class('genesys-da-code')
                scroller = Gtk.ScrolledWindow()
                scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.NEVER)
                scroller.add(body)
                bubble.pack_start(scroller, False, False, 0)
                save = Gtk.Button(label='⤓ Descargar script')
                save.get_style_context().add_class('genesys-da-save-script')
                save.set_tooltip_text('Guardar este código en un archivo')
                save.connect('clicked', lambda _button, code=chunk, lang=language:
                             self._save_script(code, lang))
                bubble.pack_start(save, False, False, 0)
            else:
                body.set_line_wrap(True)
                body.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
                body.set_max_width_chars(57)
                bubble.pack_start(body, False, False, 0)
        row.pack_start(bubble, False, False, 0)
        self.messages_box.pack_start(row, False, False, 0)
        row.show_all()
        GLib.idle_add(self._scroll_bottom)

    def _save_script(self, content, language=''):
        result = system_tools.save_script_download(content, language=language)
        if result.ok:
            self.set_status('Script guardado en ~/Downloads')
            self._speak('Script guardado en Descargas.')
        else:
            self.set_status('No se pudo guardar el script: ' + result.text)
        return False

    def _request_git(self, tool):
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto para consultar Git.')
            self.set_status('Consulta Git cancelada')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Consultando Git…')
        self.tool_thread = threading.Thread(
            target=self._run_git_tool, args=(tool, self.project_root), daemon=True)
        self.tool_thread.start()

    def _run_git_tool(self, tool, project):
        try:
            result = system_tools.execute(tool, project=project)
        except Exception as exc:
            result = system_tools.ToolResult(tool, 'Git', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _scroll_bottom(self):
        adj = self.scroll.get_vadjustment()
        adj.set_value(max(0, adj.get_upper() - adj.get_page_size()))
        return False

    def _append(self, role, text, **metadata):
        if self.store is None:
            return False
        try:
            message = self.store.append(role, text, **metadata)
        except (OSError, ValueError) as exc:
            self.store_error = str(exc)
            self.set_status('No se ha podido guardar el historial: ' + str(exc))
            self.store = None
            self._update_actions()
            return False
        self._render_message(message)
        self.last_message_id = message.get('id')
        if role in ('assistant', 'tool'):
            self._maybe_title()
        else:
            self._update_conversation_label()
        return True

    def submit_text(self, text, spoken=False, force_fast=False):
        text = text.strip()
        if not text or self.recording is not None or not self.store:
            return False
        if len(text) > 8000:
            self.set_status('El mensaje supera el límite de 8 000 caracteres.')
            return False
        agent_mode = (not force_fast and bool(getattr(self, 'agent_button', None)
                                            and self.agent_button.get_active()))
        host_multi = system_tools.host_query(text)
        file_request = system_tools.project_file_request(text)
        sandbox_code = system_tools.sandbox_request(text)
        open_file = system_tools.open_request(text)
        map_place = system_tools.map_request(text)
        git_tool = system_tools.git_request(text)
        write_file = system_tools.write_request(text)
        list_dir = system_tools.list_request(text)
        grep_search = system_tools.grep_request(text)
        folder = system_tools.folder_request(text)
        code_request = (not agent_mode and not host_multi and not file_request
                        and not sandbox_code and not open_file and not map_place
                        and not git_tool and not write_file and list_dir is None
                        and grep_search is None and folder is None
                        and system_tools.is_coding_request(text))
        if open_file:
            host_multi = []
            file_request = None
            sandbox_code = None
            tool = None
            agent = False
            code_request = False
        elif write_file:
            host_multi = []
            file_request = None
            sandbox_code = None
            tool = None
            agent = False
            code_request = False
        elif folder:
            host_multi = []
            file_request = None
            sandbox_code = None
            tool = None
            agent = False
            code_request = False
        elif list_dir is not None:
            host_multi = []
            file_request = None
            sandbox_code = None
            tool = None
            agent = False
            code_request = False
        elif grep_search is not None:
            host_multi = []
            file_request = None
            sandbox_code = None
            tool = None
            agent = False
            code_request = False
        elif sandbox_code:
            host_multi = []
            file_request = None
            tool = None
            agent = False
            code_request = False
        elif host_multi:
            file_request = None
            tool = None
            agent = False
            code_request = False
        elif agent_mode:
            file_request = None
            tool = None
            agent = True
            code_request = False
        elif code_request:
            file_request = None
            tool = None
            agent = False
        else:
            tool = None if file_request else system_tools.identify(text)
            agent = not (tool or file_request) and system_tools.needs_agent(text)
        local = bool(tool or file_request or host_multi or sandbox_code or open_file
                     or map_place or git_tool or write_file or list_dir is not None
                     or grep_search is not None or folder)
        # Local tools can answer while the model is still downloading/loading.
        # A second chat request must wait so the pending message is not replaced.
        if self.busy and not (local and self.in_flight == 'chat' and not self.ready):
            if self.in_flight == 'chat' and not self.ready:
                self.set_status('Ya hay un mensaje en cola; espera a que el modelo termine de cargar o usa una consulta del equipo.')
            return False
        if not self._append('user', text):
            return False
        message_id = getattr(self, 'last_message_id', None)
        self.spoken_input = spoken
        if git_tool:
            self._request_git(git_tool)
            return True
        if map_place:
            self._show_map(map_place)
            return True
        if open_file:
            self._request_open(open_file)
            return True
        if write_file:
            self._request_project_write(*write_file)
            return True
        if folder:
            self._request_project_analysis(*folder)
            return True
        if list_dir is not None:
            self._request_project_list(list_dir)
            return True
        if grep_search is not None:
            self._request_project_search(*grep_search)
            return True
        if sandbox_code:
            self._request_sandbox(sandbox_code)
            return True
        if code_request:
            self._dispatch_code(text)
            return True
        if host_multi:
            self.busy = True
            self.in_flight = 'tool'
            self._update_actions()
            self.set_status('Consultando el equipo…')
            self.tool_thread = threading.Thread(target=self._run_tools, args=(host_multi,), daemon=True)
            self.tool_thread.start()
            return True
        if tool == 'project_tests':
            self._request_project_tests(text)
            return True
        if file_request:
            self._request_project_file(file_request)
            return True
        if tool:
            self.busy = True
            self.in_flight = 'tool'
            self._update_actions()
            self.set_status('Consultando el equipo…')
            threading.Thread(target=self._run_tool, args=(tool,), daemon=True).start()
            return True
        if (not self.project_loaded and re.search(r'\b(?:mira|mirar|revisa|revisar|analiza|analizar|estudia|estudiar)\b.*\bproyecto\b', text, re.I)):
            self.project(None, followup=text)
            return True
        if agent:
            if self.failed:
                self._append('error', 'El motor de conversación está detenido. Pulsa «Reintentar motor» para usar el agente.')
                self.set_status('Motor detenido; el agente necesita el modelo local')
                return True
            if not self.ready:
                self.pending = text
                self.pending_id = message_id
                self.pending_agent = True
                self.busy = True
                self.in_flight = 'chat'
                self._update_actions()
                self.set_status('Mensaje en cola; el agente empezará cuando el modelo esté listo.')
                return True
            self._start_agent(text)
            return True
        self._dispatch_chat(text, message_id)
        return True

    def _run_tool(self, name):
        result = system_tools.run(name)
        GLib.idle_add(self._finish_tool, result)

    def _finish_tool(self, result):
        self.busy = False
        self.in_flight = None
        self.cancel_event = None
        self.tool_thread = None
        text = result.title + '\n' + result.text
        self._append('tool' if result.ok else 'error', text, tool=result.name)
        self.set_status('Consulta del equipo completada' if result.ok else 'No se pudo obtener el dato solicitado')
        self._update_actions()
        if result.name == 'project_tests':
            self._speak('Pruebas completadas' if result.ok else 'Las pruebas no han terminado correctamente')
        elif result.name == 'project_read':
            self._speak('He leído el archivo del proyecto.' if result.ok else 'No he podido leer el archivo del proyecto.')
        elif result.name == 'fs.open':
            self._speak('Archivo abierto.' if result.ok else 'No se pudo abrir el archivo.')
        elif result.name == 'fs.write':
            self._speak('Archivo escrito.' if result.ok else 'No se pudo escribir el archivo.')
        elif result.name == 'fs.list':
            self._speak('Listado completado.' if result.ok else 'No se pudo listar la carpeta.')
        elif result.name == 'fs.grep':
            self._speak('Búsqueda completada.' if result.ok else 'La búsqueda ha fallado.')
        elif result.name in ('fs.analyze', 'fs.count'):
            self._speak('Análisis completado.' if result.ok else 'No se pudo analizar la carpeta.')
        elif result.name.startswith('git.'):
            self._speak('Consulta de Git completada.' if result.ok else 'Git ha devuelto un error.')
        elif result.name == 'sandbox.run':
            self._speak('Sandbox completado.' if result.ok else 'El sandbox ha fallado.')
        else:
            self._speak(text)
        self._flush_pending()
        return False

    def _maybe_title(self):
        if not self.store or not self.store.messages:
            return
        conversation_id = self.store.conversation_id
        if not conversation_id or self.store.title != DEFAULT_TITLE or conversation_id in self.title_pending:
            return
        first_user = next((message.get('text', '') for message in self.store.messages
                           if message.get('role') == 'user'), '')
        first_assistant = next((message.get('text', '') for message in self.store.messages
                                if message.get('role') == 'assistant'), '')
        if not first_user:
            return
        provisional = self._clean_title(first_user, 'Conversación')
        self.store.set_title(conversation_id, provisional)
        self._update_conversation_label()
        if self.failed:
            return
        if not self.ready:
            self.title_deferred[conversation_id] = (first_user, first_assistant)
            return
        self._start_title_request(conversation_id, first_user, first_assistant)

    def _start_title_request(self, conversation_id, first_user, first_assistant):
        if conversation_id in self.title_pending:
            return
        self.title_pending.add(conversation_id)
        threading.Thread(target=self._generate_title,
                         args=(conversation_id, first_user, first_assistant), daemon=True).start()

    @staticmethod
    def _clean_title(text, fallback=''):
        value = ' '.join(str(text).strip().strip('"“”\'').split())
        value = re.sub(r'\s*:\s*\d.*$', '', value)
        value = value.strip('¿?.,;:!¡"“”\' ')
        value = re.sub(r'^(?:cu[aá]l|cual|qu[eé])\s+(?:es|son)\s+(?:la|el|los|las)?\s*',
                       '', value, flags=re.IGNORECASE)
        value = value.strip('¿?.,;:!¡"“”\' ')
        words = value.split()[:8]
        value = ' '.join(words)
        if value:
            value = value[0].upper() + value[1:]
        return value[:80] if value else fallback

    def _generate_title(self, conversation_id, user_text, assistant_text):
        request_id = uuid.uuid4().hex
        self.title_requests[request_id] = conversation_id
        prompt = f'Usuario: {user_text[:1000]}\nGenesys Desktop Agent: {(assistant_text or "(sin respuesta textual)")[:1500]}'
        try:
            self._write_backend({'action': 'title', 'id': request_id, 'text': prompt})
        except (OSError, RuntimeError, ValueError):
            self.title_requests.pop(request_id, None)
            self.title_pending.discard(conversation_id)

    def _run_tools(self, names):
        results = [system_tools.run(name) for name in names]
        GLib.idle_add(self._finish_tools, results)

    def _finish_tools(self, results):
        self.busy = False
        self.in_flight = None
        self.cancel_event = None
        self.tool_thread = None
        for result in results:
            text_value = result.title + '\n' + result.text
            self._append('tool' if result.ok else 'error', text_value, tool=result.name)
        ok = all(result.ok for result in results)
        self.set_status('Consulta del equipo completada' if ok else 'Alguna consulta no se pudo completar')
        self._update_actions()
        spoken = '; '.join(f'{result.title}: {result.text.splitlines()[0]}'
                           for result in results if result.ok and result.text)
        self._speak(spoken[:4000] if spoken else 'Consulta completada')
        self._flush_pending()
        return False

    def _flush_pending(self):
        if self.pending and self.ready and not self.busy:
            pending, self.pending = self.pending, None
            pending_id, self.pending_id = getattr(self, 'pending_id', None), None
            agent, self.pending_agent = self.pending_agent, False
            code, self.pending_code = self.pending_code, False
            if agent:
                self._start_agent(pending)
            elif code:
                self._dispatch_code(pending)
            else:
                self._dispatch_chat(pending, pending_id)
        return False

    def _start_agent(self, text):
        if self.failed:
            self._append('error', 'El motor de conversación está detenido. Pulsa «Reintentar motor» para usar el agente.')
            self.set_status('Motor detenido; el agente necesita el modelo local')
            return
        self.busy = True
        self.in_flight = 'agent'
        self.cancel_event = threading.Event()
        self._update_actions()
        self.set_status('Planificando con herramientas…')
        self.agent_thread = threading.Thread(target=self._run_agent, args=(text,), daemon=True)
        self.agent_thread.start()

    def _recent_context(self, max_chars=2000):
        messages = self.store.messages[:-1] if self.store else []
        for message in reversed(messages):
            if message.get('role') == 'assistant' and isinstance(message.get('text'), str):
                return message['text'][:max_chars]
        return ''

    def _run_agent(self, text):
        try:
            outcome = agent_loop.run(
                text,
                plan=self._plan,
                execute=self._execute_agent_tool,
                confirm=self._confirm_agent,
                select_project=self._select_project_async,
                cancel=self.cancel_event,
                on_tool=self._agent_tool_done,
                project=self.project_root,
                context=self._recent_context(),
            )
        except Exception as exc:
            outcome = ('error', str(exc))
        GLib.idle_add(self._finish_agent, outcome)

    def _plan(self, system, prompt):
        request_id = uuid.uuid4().hex
        event = threading.Event()
        with self.plan_lock:
            self.plan_id = request_id
            self.plan_event = event
            self.plan_result = None
        try:
            # Reasoning models need room for the chain of thought before the
            # JSON action; non-reasoning models still stop at EOG.
            self._write_backend({'action': 'plan', 'id': request_id, 'system': system,
                                 'text': prompt, 'max_tokens': 1024, 'temperature': 0.1})
        except (OSError, RuntimeError) as exc:
            with self.plan_lock:
                self.plan_event = None
                self.plan_id = None
            raise RuntimeError(f'No puedo comunicarme con el motor: {exc}') from exc
        deadline = time.monotonic() + 300
        while not event.wait(timeout=0.2):
            if self.cancel_event and self.cancel_event.is_set():
                with self.plan_lock:
                    self.plan_event = None
                    self.plan_id = None
                raise RuntimeError('Agente cancelado')
            if time.monotonic() > deadline:
                with self.plan_lock:
                    self.plan_event = None
                    self.plan_id = None
                raise RuntimeError('El planificador no respondió a tiempo')
        with self.plan_lock:
            result = self.plan_result
            self.plan_result = None
            self.plan_event = None
            self.plan_id = None
        if result is None:
            if self.cancel_event and self.cancel_event.is_set():
                raise RuntimeError('Agente cancelado')
            raise RuntimeError('El motor se detuvo durante la planificación')
        return result

    def _execute_agent_tool(self, tool, args, project):
        return system_tools.execute(tool, args, project=project,
                                    cancel=self.cancel_event, state_dir=HOME / 'chat')

    def _agent_tool_done(self, tool, result):
        GLib.idle_add(self._append_agent_tool, tool, result)

    def _append_agent_tool(self, tool, result):
        text = f'{tool}\n{result.title}\n{result.text}'
        self._append('tool' if result.ok else 'error', text, tool=tool)
        return False

    def _finish_agent(self, outcome):
        self.busy = False
        self.in_flight = None
        self.cancel_event = None
        self.agent_thread = None
        kind, text = outcome
        if kind == 'answer':
            self._append('assistant', text)
            self.set_status('Lista para ayudarte')
            self._speak(text)
        elif kind == 'cancelled':
            self._append('tool', text, tool='agent')
            self.set_status('Agente cancelado')
        else:
            self._append('error', text)
            self.set_status('No se pudo completar la tarea')
        self._update_actions()
        self._flush_pending()
        return False

    def _confirm_agent(self, tool, args, detail):
        answer = {'ok': False}
        holder = {'dialog': None}
        done = threading.Event()

        def ask():
            if self.cancel_event and self.cancel_event.is_set():
                done.set()
                return False
            self.open_chat()
            dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                       buttons=Gtk.ButtonsType.NONE, text=f'¿Permitir {tool}?')
            dialog.format_secondary_text((detail or tool)[:4000])
            dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Permitir', Gtk.ResponseType.OK)
            dialog.set_default_response(Gtk.ResponseType.CANCEL)
            holder['dialog'] = dialog
            response = dialog.run()
            holder['dialog'] = None
            dialog.destroy()
            answer['ok'] = response == Gtk.ResponseType.OK
            done.set()
            return False

        GLib.idle_add(ask)
        while not done.wait(timeout=0.2):
            if self.cancel_event and self.cancel_event.is_set():
                def close_dialog():
                    if holder['dialog'] is not None:
                        holder['dialog'].response(Gtk.ResponseType.CANCEL)
                    return False
                GLib.idle_add(close_dialog)
                return False
        return answer['ok']

    def _select_project_async(self):
        result = {'path': None}
        done = threading.Event()

        def ask():
            result['path'] = self._select_project()
            done.set()
            return False

        GLib.idle_add(ask)
        GLib.idle_add(self.set_status, 'Selecciona una carpeta para continuar…')
        if not done.wait(timeout=90):
            GLib.idle_add(self.set_status, 'No se seleccionó carpeta; operación cancelada.')
            return None
        if result['path']:
            self.project_root = result['path']
        return result['path']

    def _select_project(self):
        self.open_chat()
        dialog = Gtk.FileChooserDialog(title='Seleccionar carpeta del proyecto', parent=self.window,
                                       action=Gtk.FileChooserAction.SELECT_FOLDER)
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Seleccionar', Gtk.ResponseType.OK)
        response = dialog.run()
        path = dialog.get_filename()
        dialog.destroy()
        return path if response == Gtk.ResponseType.OK else None

    def _request_project_file(self, request):
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha leído ningún archivo.')
            self.set_status('Lectura cancelada')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self._update_actions()
        self.set_status('Leyendo un archivo del proyecto…')
        threading.Thread(target=self._run_project_file, args=(self.project_root, request), daemon=True).start()

    def _run_project_file(self, project, request):
        try:
            result = system_tools.read_project_file(project, request)
        except Exception as exc:
            result = system_tools.ToolResult('project_read', 'Archivo del proyecto', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_open(self, path):
        self.open_chat()
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha abierto ningún archivo.')
            self.set_status('Apertura cancelada')
            self._flush_pending()
            return
        detail = system_tools.preview('fs.open', {'path': path}, self.project_root)
        dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                   buttons=Gtk.ButtonsType.NONE, text='¿Abrir archivo?')
        dialog.format_secondary_text(detail + '\n\nSe usará la aplicación predeterminada del escritorio.')
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Abrir', Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self._append('tool', 'Apertura de archivo cancelada.', tool='fs.open')
            self.set_status('Apertura cancelada')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Abriendo archivo…')
        self.tool_thread = threading.Thread(target=self._run_open,
                                            args=(self.project_root, path), daemon=True)
        self.tool_thread.start()

    def _run_open(self, project, path):
        try:
            result = system_tools.open_project_path(project, path)
        except Exception as exc:
            result = system_tools.ToolResult('fs.open', 'Archivo abierto', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_project_write(self, path, content):
        self.open_chat()
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha creado ningún archivo.')
            self.set_status('Creación cancelada')
            self._flush_pending()
            return
        detail = system_tools.preview('fs.write', {'path': path, 'content': content},
                                      self.project_root)
        dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                   buttons=Gtk.ButtonsType.NONE,
                                   text='¿Crear o sobrescribir archivo?')
        dialog.format_secondary_text(detail)
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Escribir', Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self._append('tool', 'Creación de archivo cancelada.', tool='fs.write')
            self.set_status('Creación cancelada')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Escribiendo archivo…')
        self.tool_thread = threading.Thread(target=self._run_project_write,
                                            args=(self.project_root, path, content), daemon=True)
        self.tool_thread.start()

    def _run_project_write(self, project, path, content):
        try:
            result = system_tools.write_project_file(project, path, content)
        except Exception as exc:
            result = system_tools.ToolResult('fs.write', 'Archivo escrito', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_project_list(self, path):
        self.open_chat()
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha listado ninguna carpeta.')
            self.set_status('Listado cancelado')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Listando la carpeta del proyecto…')
        self.tool_thread = threading.Thread(target=self._run_project_list,
                                            args=(self.project_root, path), daemon=True)
        self.tool_thread.start()

    def _run_project_list(self, project, path):
        try:
            result = system_tools.list_project(project, path)
        except Exception as exc:
            result = system_tools.ToolResult('fs.list', 'Listado', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_project_search(self, pattern, path):
        self.open_chat()
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha buscado nada.')
            self.set_status('Búsqueda cancelada')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = threading.Event()
        self._update_actions()
        self.set_status('Buscando en el proyecto…')
        self.tool_thread = threading.Thread(target=self._run_project_search,
                                            args=(self.project_root, pattern, path), daemon=True)
        self.tool_thread.start()

    def _run_project_search(self, project, pattern, path):
        try:
            result = system_tools.grep_project(project, pattern, path,
                                               cancelled=self.cancel_event)
        except Exception as exc:
            result = system_tools.ToolResult('fs.grep', 'Búsqueda', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_project_analysis(self, path, mode):
        self.open_chat()
        base = self.project_root
        if path:
            candidate = Path(path).expanduser()
            if not candidate.is_absolute():
                if not base:
                    base = self._select_project()
                if not base:
                    self._append('error', 'No se seleccionó ningún proyecto; no se ha analizado ninguna carpeta.')
                    self.set_status('Análisis cancelado')
                    self._flush_pending()
                    return
                candidate = Path(base) / candidate
            try:
                target = candidate.resolve(strict=True)
            except OSError:
                self._append('error', f'No encuentro la carpeta «{path}».')
                self.set_status('Análisis cancelado')
                self._flush_pending()
                return
            if not target.is_dir():
                self._append('error', f'«{path}» no es una carpeta.')
                self.set_status('Análisis cancelado')
                self._flush_pending()
                return
            allowed = None
            if base:
                root = Path(base).resolve()
                if target == root or root in target.parents:
                    allowed = str(root)
            target_label = str(target)
        else:
            if not base:
                base = self._select_project()
            if not base:
                self._append('error', 'No se seleccionó ningún proyecto; no se ha analizado ninguna carpeta.')
                self.set_status('Análisis cancelado')
                self._flush_pending()
                return
            target = Path(base).resolve()
            allowed = str(target)
            target_label = str(target)
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Analizando la carpeta…' if mode == 'analyze' else 'Contando archivos…')
        self.tool_thread = threading.Thread(
            target=self._run_project_analysis,
            args=(target_label, allowed, mode), daemon=True)
        self.tool_thread.start()

    def _run_project_analysis(self, target, allowed, mode):
        try:
            result = system_tools.analyze_path(target, allowed_root=allowed, mode=mode)
        except Exception as exc:
            result = system_tools.ToolResult('fs.analyze', 'Análisis de carpeta', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_sandbox(self, code):
        self.open_chat()
        dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                   buttons=Gtk.ButtonsType.NONE, text='¿Ejecutar código en el sandbox?')
        dialog.format_secondary_text(
            'Bubblewrap: sin red, HOME oculto, sistema de solo lectura.\n\n' + code[:1500])
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Ejecutar', Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self._append('tool', 'Ejecución en sandbox cancelada.', tool='sandbox.run')
            self.set_status('Sandbox cancelado')
            self._flush_pending()
            return
        self.busy = True
        self.in_flight = 'tool'
        self.cancel_event = None
        self._update_actions()
        self.set_status('Ejecutando en sandbox…')
        self.tool_thread = threading.Thread(target=self._run_sandbox, args=(code,), daemon=True)
        self.tool_thread.start()

    def _run_sandbox(self, code):
        try:
            result = system_tools.sandbox_run(code)
        except Exception as exc:
            result = system_tools.ToolResult('sandbox.run', 'Sandbox', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _request_project_tests(self, request):
        self.open_chat()
        if not self.project_root:
            self.project_root = self._select_project()
        if not self.project_root:
            self._append('error', 'No se seleccionó ningún proyecto; no se ha ejecutado nada.')
            self.set_status('Pruebas canceladas')
            return
        try:
            argv = system_tools.project_test_command(self.project_root, request)
        except (OSError, ValueError) as exc:
            self._append('error', str(exc))
            self.set_status('No se pudieron preparar las pruebas')
            return
        dialog = Gtk.MessageDialog(parent=self.window, message_type=Gtk.MessageType.QUESTION,
                                   buttons=Gtk.ButtonsType.NONE, text='¿Ejecutar pruebas del proyecto?')
        dialog.format_secondary_text('Carpeta: ' + self.project_root + '\nComando: ' + shlex.join(argv) +
                                     '\n\nEl código del proyecto se ejecutará con tus permisos y puede modificar archivos o acceder a Internet. Tiempo máximo: 60 segundos.')
        dialog.add_buttons('Cancelar', Gtk.ResponseType.CANCEL, 'Ejecutar pruebas', Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        response = dialog.run()
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self._append('tool', 'Ejecución cancelada; no se ha iniciado ningún proceso.', tool='project_tests')
            self.set_status('Pruebas canceladas')
            return
        self.cancel_event = threading.Event()
        self.busy = True
        self.in_flight = 'project_tests'
        self.set_status('Ejecutando pruebas del proyecto…')
        self._update_actions()
        self.tool_thread = threading.Thread(target=self._run_project_tests, args=(argv, self.project_root, self.cancel_event), daemon=True)
        self.tool_thread.start()

    def _run_project_tests(self, argv, project, cancelled):
        try:
            result = system_tools.run_project_tests(argv, project, cancelled)
        except Exception as exc:
            result = system_tools.ToolResult('project_tests', 'Pruebas del proyecto', str(exc), False)
        GLib.idle_add(self._finish_tool, result)

    def _cancel_tool(self, _button):
        if self.in_flight == 'agent' and self.cancel_event:
            self.cancel_event.set()
            self.set_status('Cancelando el agente…')
            return
        if self.downloading and self.process:
            self.download_cancelled = True
            self.set_status('Cancelando la descarga del modelo…')
            try:
                self.process.terminate()
            except OSError:
                pass
            return
        if self.cancel_event:
            self.cancel_event.set()
            self.set_status('Cancelando las pruebas…')

    def _restart_backend(self, _button=None):
        if self.process and self.process.poll() is None:
            return
        if self.recording:
            return
        self.failed = False
        self.ready = False
        self.downloading = False
        self.download_cancelled = False
        self.pending_agent = False
        self.set_status('Reiniciando el motor local…')
        self._update_actions()
        threading.Thread(target=self.start_backend, daemon=True).start()

    def _chat_history(self, max_chars=6000, exclude_id=None):
        messages = [m for m in self.store.messages
                    if m.get('id') != exclude_id
                    and m.get('role') in ('user', 'assistant', 'tool')]
        selected = []
        total = 0
        for message in reversed(messages):
            text = message.get('text', '')
            if not isinstance(text, str):
                continue
            if message.get('role') == 'tool':
                text = text[:2000]
            cost = len(text) + 24
            if total + cost > max_chars:
                break
            selected.append({'role': message['role'], 'text': text})
            total += cost
        return list(reversed(selected))

    def _write_backend(self, payload):
        with self.backend_lock:
            if not self.process or self.process.poll() is not None:
                raise RuntimeError('El motor no está disponible')
            self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
            self.process.stdin.flush()

    def _dispatch_code(self, text):
        if self.failed:
            self._append('error', 'El motor de conversación está detenido. Pulsa «Reintentar motor».')
            self.set_status('Motor detenido; no se puede escribir código')
            return
        self.busy = True
        self.in_flight = 'chat'
        self._update_actions()
        if not self.ready:
            self.pending = text
            self.pending_code = True
            self.set_status('Cargando modelo… El código se escribirá al terminar.')
            return
        self.pending_code = False
        try:
            self._write_backend({'action': 'code', 'text': text,
                                 'max_tokens': 1024, 'temperature': 0.2})
            self.set_status('Escribiendo código…')
        except (BrokenPipeError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            self.handle({'type': 'error', 'text': 'No puedo comunicarme con el motor: ' + str(exc)})

    def _dispatch_chat(self, text, message_id=None):
        if self.failed:
            self._append('error', 'El motor de conversación está detenido. Pulsa «Reintentar motor» o usa las herramientas locales.')
            self.set_status('Motor detenido; pulsa «Reintentar motor» o usa las herramientas locales')
            return
        self.busy = True
        self.in_flight = 'chat'
        self._update_actions()
        if not self.ready:
            self.pending = text
            self.pending_id = message_id
            self.set_status('Mensaje en cola; se enviará al terminar la descarga.' if self.downloading
                            else 'Cargando modelo… Tu mensaje se enviará al terminar.')
            if self.spoken_input:
                self._speak('Cargando modelo. Te responderé cuando esté listo.')
            return
        payload = {'action': 'chat', 'text': text,
                   'history': self._chat_history(exclude_id=message_id)}
        try:
            self._write_backend(payload)
            self.set_status('Pensando…')
        except (BrokenPipeError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            self.handle({'type': 'error', 'text': 'No puedo comunicarme con el motor: ' + str(exc)})

    def start_backend(self):
        env = inference_environment(read_config(), self.backend, os.environ)
        process = None
        try:
            process = subprocess.Popen([str(self.backend)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
            self.process = process
            stderr_tail = ['']

            def read_stderr():
                try:
                    while True:
                        chunk = process.stderr.read(1024)
                        if not chunk:
                            break
                        stderr_tail[0] = (stderr_tail[0] + chunk)[-4000:]
                except (OSError, ValueError):
                    pass

            stderr_thread = threading.Thread(target=read_stderr, daemon=True)
            stderr_thread.start()
            for line in process.stdout:
                try:
                    GLib.idle_add(self.handle, json.loads(line))
                except json.JSONDecodeError:
                    continue
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            stderr_thread.join(timeout=1)
            if process.returncode not in (None, 0) and stderr_tail[0].strip():
                GLib.idle_add(self.handle, {'type': 'error', 'text':
                              'El motor terminó con un error nativo:\n' + stderr_tail[0].strip()})
            GLib.idle_add(self.backend_stopped, process)
        except OSError as exc:
            GLib.idle_add(self.handle, {'type': 'error', 'text': str(exc)})
            GLib.idle_add(self.backend_stopped, process)

    def backend_stopped(self, process=None):
        if process is not None and process is not self.process:
            return False
        if process is not None:
            self.process = None
        self.ready = False
        self.failed = True
        with self.plan_lock:
            if self.plan_event is not None:
                self.plan_result = None
                self.plan_event.set()
        cancelled = self.downloading and self.download_cancelled and not self.ready
        self.downloading = False
        self.download_cancelled = False
        if cancelled:
            self._append('error', 'Descarga del modelo cancelada. Pulsa «Reintentar motor» para volver a intentarlo.')
        elif self.pending:
            self._append('error', 'El motor se ha detenido antes de responder. Tu mensaje permanece guardado.')
        self.pending = None
        self.pending_agent = False
        self.pending_code = False
        self.title_pending.clear()
        self.title_requests.clear()
        self.title_deferred.clear()
        if self.in_flight not in ('tool', 'project_tests', 'agent'):
            self.busy = False
            self.in_flight = None
        self._update_actions()
        self.set_status('Descarga cancelada' if cancelled else 'Motor detenido; pulsa «Reintentar motor» o usa las herramientas locales')
        return False

    def handle(self, event):
        kind, text = event.get('type'), event.get('text', '')
        if kind == 'legacy_history':
            if self.store and not self.store.legacy_imported:
                try:
                    imported = self.store.import_legacy(event.get('messages', []))
                    if imported:
                        self._reload_messages()
                    else:
                        self._update_conversation_label()
                except (OSError, ValueError) as exc:
                    self.set_status('No se pudo recuperar el historial anterior: ' + str(exc))
            return False
        if kind == 'plan':
            self.update_metrics(event.get('usage'))
            with self.plan_lock:
                if event.get('id') == self.plan_id and self.plan_event is not None:
                    self.plan_result = text
                    self.plan_event.set()
            return False
        if kind == 'title':
            conversation_id = self.title_requests.pop(event.get('id'), None)
            if conversation_id:
                title = self._clean_title(event.get('text', ''), '')
                if title and self.store:
                    self.store.set_title(conversation_id, title)
                self.title_pending.discard(conversation_id)
                if self.store and conversation_id == self.store.conversation_id:
                    self._update_conversation_label()
            return False
        if kind == 'ready':
            self.ready = True
            self.failed = False
            self.downloading = False
            self.download_cancelled = False
            self.update_metrics(n_ctx=event.get('n_ctx'))
            for conversation_id, (first_user, first_assistant) in list(self.title_deferred.items()):
                self.title_deferred.pop(conversation_id, None)
                self._start_title_request(conversation_id, first_user, first_assistant)
            if self.pending and self.in_flight not in ('tool', 'project_tests', 'agent'):
                self.busy = False
                self._flush_pending()
                return False
            if self.pending:
                self.set_status('Modelo listo; termino la consulta del equipo y envío tu mensaje.')
            elif not self.busy and not self.recording:
                self.set_status(text)
        elif kind == 'download':
            downloaded = int(event.get('downloaded') or 0)
            total = int(event.get('total') or 0)
            self.downloading = True
            suffix = ' · mensaje en cola' if self.pending else ''
            if total > 0:
                percent = min(100, downloaded * 100 // total)
                self.set_status(f'Descargando el modelo… {percent} % ({downloaded / 1048576:.1f} / {total / 1048576:.1f} MiB){suffix}')
            else:
                self.set_status(f'Descargando el modelo… {downloaded / 1048576:.1f} MiB{suffix}')
        elif kind == 'status':
            if text.startswith('Cargando el modelo'):
                self.downloading = False
            if self.in_flight not in ('tool', 'project_tests', 'agent') and not self.recording:
                self.set_status(text)
        elif kind == 'warning':
            self._append('error', text)
            self.set_status(text)
        elif kind == 'answer':
            self.busy = False
            self.in_flight = None
            self.update_metrics(event.get('usage'))
            self._append('assistant', text)
            self.set_status('Lista para ayudarte')
            self._speak(text)
        elif kind == 'done':
            previous = self.in_flight
            self.busy = False
            self.in_flight = None
            self._append('tool', text, tool='project')
            self.set_status(text)
            if previous == 'project':
                self.project_loaded = True
            followup, self.followup = self.followup, None
            if followup:
                # The follow-up is a new user turn: persist it before sending it
                # so the visible conversation and the backend history agree.
                message = 'Analiza el proyecto seleccionado: ' + followup
                if self._append('user', message):
                    self._dispatch_chat(message, self.last_message_id)
        elif kind == 'error':
            with self.plan_lock:
                if self.plan_event is not None:
                    self.plan_result = None
                    self.plan_event.set()
            if self.in_flight == 'agent':
                return False
            self.busy = False
            self.in_flight = None
            self.followup = None
            if self.downloading and self.download_cancelled:
                self.set_status('Descarga cancelada')
            else:
                self._append('error', text)
                self.set_status('Ha ocurrido un error')
        self._update_actions()
        return False

    def _speak(self, text):
        if self.speech_button.get_active():
            def speak():
                try:
                    subprocess.run(['spd-say', '-l', 'es', '--', text[:4000]], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except OSError:
                    GLib.idle_add(self.set_status, 'La lectura de voz no está disponible')
            threading.Thread(target=speak, daemon=True).start()

    def project(self, _button, followup=None):
        if self.busy or self.recording:
            return
        path = self._select_project()
        if not path:
            if followup:
                self._append('error', 'No se seleccionó ningún proyecto.')
            return
        self.project_root = path
        if not self.ready or self.failed:
            self._append('error', 'El motor todavía no está listo para indexar el proyecto. Inténtalo cuando termine de cargar.')
            return
        self.busy = True
        self.in_flight = 'project'
        self.followup = followup
        self._update_actions()
        self.set_status('Analizando proyecto…')
        try:
            self._write_backend({'action': 'project', 'path': path})
        except (BrokenPipeError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            self.handle({'type': 'error', 'text': str(exc)})

    def toggle_voice(self, *_):
        if self.recording:
            self.recording.terminate()
            self.recording = None
            self.busy = True
            self.voice_button.set_label('🎙 Hablar')
            self.set_status('Transcribiendo…')
            self._update_actions()
            return
        if self.busy or not self.store:
            return
        if not VOSK_MODEL.is_dir() or not VOSK_LIB.is_file():
            self.set_status('Falta el modelo de voz. Reinstala Genesys Desktop Agent o ejecuta preparar-voz.sh.')
            return
        try:
            result = subprocess.run(['pactl', 'list', 'short', 'sources'], capture_output=True, text=True, check=True)
            sources = [line.split('\t')[1] for line in result.stdout.splitlines() if '\t' in line]
            default = subprocess.run(['pactl', 'get-default-source'], capture_output=True, text=True, check=True).stdout.strip()
            source = default if default in sources and not default.endswith('.monitor') else next((s for s in sources if not s.endswith('.monitor')), None)
            if not source:
                raise RuntimeError('No hay ningún micrófono disponible')
            self.recording = subprocess.Popen(['parec', '--format=s16le', '--rate=16000', '--channels=1', '--device', source], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            self.set_status('Micrófono no disponible: ' + str(exc))
            return
        self.voice_button.set_label('■ Terminar de hablar')
        self.set_status('Escuchando… Pulsa «Terminar de hablar» cuando acabes.')
        self._update_actions()
        self.open_chat()
        threading.Thread(target=self.transcribe, args=(self.recording,), daemon=True).start()

    def transcribe(self, recording):
        recognizer = None
        try:
            from voz import Recognizer
            recognizer = Recognizer(VOSK_LIB, VOSK_MODEL)
            parts = []
            while True:
                data = recording.stdout.read(8000)
                if not data:
                    break
                part = recognizer.accept(data)
                if part:
                    parts.append(part)
            parts.append(recognizer.final())
            recording.wait(timeout=5)
            if recording.returncode not in (0, -15):
                raise RuntimeError(recording.stderr.read().decode(errors='replace') or 'No se pudo capturar audio')
            GLib.idle_add(self.transcribed, ' '.join(p for p in parts if p).strip(), None)
        except Exception as exc:
            if recording.poll() is None:
                recording.terminate()
            GLib.idle_add(self.transcribed, '', str(exc))
        finally:
            if recognizer:
                recognizer.close()

    def transcribed(self, text, error):
        self.busy = False
        self.recording = None
        self.voice_button.set_label('🎙 Hablar')
        self._update_actions()
        if error:
            self.set_status('Error de voz: ' + error)
        elif text:
            self.submit_text(text, spoken=True)
        else:
            self.set_status('No se ha detectado voz; inténtalo de nuevo')
        return False

    def quit(self, *_):
        if self.cancel_event:
            self.cancel_event.set()
            if self.tool_thread:
                self.tool_thread.join(timeout=3)
            if self.agent_thread:
                self.agent_thread.join(timeout=3)
        if self.recording:
            self.recording.terminate()
        if self.process and self.process.poll() is None:
            try:
                self.process.stdin.write('{"action":"quit"}\n')
                self.process.stdin.flush()
            except OSError:
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    self.process.terminate()
                    self.process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        self.process.kill()
                    except OSError:
                        pass
        Gtk.main_quit()


if __name__ == '__main__':
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(HOME, 0o700)
    except OSError:
        pass
    lock = open(HOME / 'indicator.lock', 'a+')
    try:
        os.chmod(HOME / 'indicator.lock', 0o600)
    except OSError:
        pass
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            lock.seek(0)
            pid = int(lock.read().strip())
            if not process_is_genesys(pid):
                raise OSError('PID obsoleto')
            os.kill(pid, signal.SIGUSR1)
        except (OSError, ValueError):
            subprocess.run(['notify-send', '-i', 'audio-input-microphone', 'Genesys Desktop Agent',
                            'Genesys Desktop Agent ya está abierta. Pulsa Genesys Desktop Agent en la barra superior.'], check=False)
        sys.exit(0)
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    app = GenesysDesktopAgent()
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, app.toggle_chat)
    Gtk.main()
