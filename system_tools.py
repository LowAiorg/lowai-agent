"""Local host, project, shell and web tools used by Genesys Desktop Agent's agent loop."""
from dataclasses import dataclass
from datetime import datetime
import difflib
import html
import json
import os
from pathlib import Path
import platform
import re
import resource
import selectors
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import urllib.request


@dataclass(frozen=True)
class ToolResult:
    name: str
    title: str
    text: str
    ok: bool = True


def _fold(text):
    return ''.join(ch for ch in unicodedata.normalize('NFKD', text.lower())
                   if not unicodedata.combining(ch))


def _distance(left, right):
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[j - 1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _near(token, target):
    """Accept common typos without matching unrelated short words."""
    if token == target:
        return True
    if len(token) < 5 or abs(len(token) - len(target)) > 2 or token[:2] != target[:2]:
        return False
    return _distance(token, target) <= (1 if len(target) < 8 else 2)


def _has(value, targets):
    tokens = re.findall(r'[a-z0-9]+', value)
    return any(_near(token, target) for token in tokens for target in targets)


DEVICE_WORDS = ('equipo', 'ordenador', 'computador', 'computadora', 'pc', 'portatil',
                'sistema', 'procesador', 'cpu', 'hardware', 'disco', 'nvme', 'maquina')
TEMPERATURE_WORDS = ('temperatura', 'temperaturas', 'calor', 'caliente')
WEATHER_WORDS = ('clima', 'tiempo', 'pronostico', 'lluvia', 'nieve', 'sol', 'exterior',
                 'fuera', 'ambiente', 'manana', 'hoy', 'madrid')
START_WORDS = ('ejecuta', 'ejecutar', 'corre', 'correr', 'lanza', 'lanzar', 'pasa', 'pasar')
TEST_WORDS = ('prueba', 'pruebas', 'test', 'tests')
MEMORY_WORDS = ('memoria', 'ram')
MEMORY_CONTEXT = ('cuanta', 'cuanto', 'uso', 'usada', 'libre', 'disponible', 'tengo',
                  'estado', 'memoria', 'ram')
DISK_WORDS = ('disco', 'almacenamiento', 'espacio')
DISK_CONTEXT = ('disco', 'almacenamiento', 'libre', 'disponible', 'espacio', 'queda', 'ocupado')
CPU_WORDS = ('cpu', 'procesador')
CPU_CONTEXT = ('uso', 'carga', 'procesador', 'cpu', 'modelo', 'tengo')
SYSTEM_WORDS = ('informacion', 'caracteristicas', 'datos')
NETWORK_WORDS = ('ip', 'wifi', 'ethernet', 'conexion', 'conectividad', 'gateway', 'lan', 'dns')
HELP_WORDS = ('ayuda', 'ayudame', 'ayudar', 'herramientas', 'capacidades')


def _wants_help(value):
    if _has(value, HELP_WORDS):
        return True
    return bool(re.search(r'\b(?:que|qué)\s+(?:puedes|sabes)\s+hacer\b', value)
                or re.search(r'\b(?:que|qué)\s+funciones\b', value)
                or re.search(r'\bpara\s+que\s+sirves\b', value))


def identify(text):
    """Only route clear requests; tolerate common typos and spelling variants."""
    value = _fold(text)
    if _has(value, START_WORDS) and _has(value, TEST_WORDS):
        return 'project_tests'
    if _has(value, ('hora', 'fecha', 'reloj')) and not _has(value, CODE_WORDS):
        return 'datetime'
    if _has(value, TEMPERATURE_WORDS):
        # A device word makes it unambiguous; otherwise avoid weather questions.
        if _has(value, DEVICE_WORDS) or not _has(value, WEATHER_WORDS):
            return 'temperature'
    if _has(value, MEMORY_WORDS) and _has(value, MEMORY_CONTEXT):
        return 'memory'
    if _has(value, DISK_WORDS) and _has(value, DISK_CONTEXT):
        return 'disk'
    if _has(value, CPU_WORDS) and _has(value, CPU_CONTEXT):
        return 'cpu'
    if _has(value, NETWORK_WORDS) or (_has(value, ('mac',))
                                      and _has(value, ('direccion', 'fisica', 'address'))):
        return 'network'
    if _wants_help(value):
        return 'help'
    if _has(value, SYSTEM_WORDS) and _has(value, DEVICE_WORDS):
        return 'system'
    return None


def _read(path):
    try:
        return path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError):
        return ''


def _celsius(path):
    value = _read(path)
    try:
        result = int(value) / 1000.0
    except (TypeError, ValueError):
        return None
    return result if -50.0 <= result <= 200.0 else None


def temperatures(sys_root=Path('/sys')):
    readings = []
    seen = set()
    for device in sorted((sys_root / 'class/hwmon').glob('hwmon*')):
        name = _read(device / 'name') or device.name
        for path in sorted(device.glob('temp[0-9]*_input')):
            match = re.fullmatch(r'temp(\d+)_input', path.name)
            if not match:
                continue
            value = _celsius(path)
            if value is None:
                continue
            label = _read(device / ('temp' + match.group(1) + '_label')) or ('sensor ' + match.group(1))
            canonical = os.path.realpath(path)
            if canonical in seen:
                continue
            seen.add(canonical)
            readings.append((name, label, value, str(path)))
    # Thermal zones often expose the same CPU sensor as hwmon. Only show zones
    # when hwmon provided no readings, rather than presenting duplicates.
    if not readings:
        for zone in sorted((sys_root / 'class/thermal').glob('thermal_zone*')):
            path = zone / 'temp'
            value = _celsius(path)
            if value is not None:
                readings.append((_read(zone / 'type') or zone.name, 'zona térmica', value, str(path)))
    if not readings:
        return ToolResult('temperature', 'Temperatura',
                          'No encuentro sensores de temperatura legibles. El equipo puede no exponerlos o faltar permisos.', False)
    # Package/composite first, then a short list; report source rather than
    # claiming all sensors measure CPU temperature.
    readings.sort(key=lambda r: (not any(x in r[1].lower() for x in ('package', 'composite', 'tdie', 'tctl')), r[0], r[1]))
    lines = [f'{name} · {label}: {value:.1f} °C\n  Fuente: {path}' for name, label, value, path in readings[:8]]
    if len(readings) > 8:
        lines.append(f'Hay {len(readings) - 8} sensores adicionales.')
    lines.append('Lectura local · ' + datetime.now().astimezone().strftime('%H:%M:%S'))
    return ToolResult('temperature', 'Temperatura del equipo', '\n'.join(lines))


def memory(proc_root=Path('/proc')):
    values = {}
    for line in _read(proc_root / 'meminfo').splitlines():
        parts = line.replace(':', '').split()
        if len(parts) >= 2 and parts[1].isdigit():
            values[parts[0]] = int(parts[1]) * 1024
    total, available = values.get('MemTotal'), values.get('MemAvailable')
    if not total or available is None or available > total:
        return ToolResult('memory', 'Memoria', 'No puedo leer los datos de memoria de este equipo.', False)
    used = total - available
    gib = 1024 ** 3
    return ToolResult('memory', 'Memoria RAM',
                      f'Total: {total / gib:.1f} GiB\nDisponible: {available / gib:.1f} GiB\nEn uso aproximado: {used / gib:.1f} GiB ({used / total * 100:.0f} %)\nFuente: /proc/meminfo')


def disk(path=None):
    target = Path(path) if path is not None else Path.home()
    try:
        stat = os.statvfs(target)
        total = stat.f_blocks * stat.f_frsize
        available = stat.f_bavail * stat.f_frsize
        used = (stat.f_blocks - stat.f_bfree) * stat.f_frsize
        if total <= 0:
            raise OSError('tamaño del sistema de archivos no disponible')
    except OSError as exc:
        return ToolResult('disk', 'Almacenamiento', f'No puedo consultar el almacenamiento de {target}: {exc.strerror or str(exc)}', False)
    gib = 1024 ** 3
    return ToolResult('disk', 'Almacenamiento',
                      f'Ubicación: {target}\nTotal: {total / gib:.1f} GiB\nDisponible para tu usuario: {available / gib:.1f} GiB\nOcupado: {used / gib:.1f} GiB')


def cpu(proc_root=Path('/proc')):
    info = _read(proc_root / 'cpuinfo')
    model = next((line.split(':', 1)[1].strip() for line in info.splitlines() if line.startswith('model name') and ':' in line), '')
    load = _read(proc_root / 'loadavg').split()
    lines = [f'Procesador: {model or "no disponible"}', f'Procesadores lógicos del sistema: {os.cpu_count() or "no disponible"}']
    first = _cpu_sample(proc_root)
    if first:
        time.sleep(.2)
        second = _cpu_sample(proc_root)
        if second:
            elapsed = second[0] - first[0]
            idle = second[1] - first[1]
            if elapsed > 0 and 0 <= idle <= elapsed:
                lines.append(f'Uso aproximado de CPU: {(elapsed - idle) / elapsed * 100:.0f} %')
    if len(load) >= 3:
        lines.append(f'Carga media (1 / 5 / 15 min): {load[0]} / {load[1]} / {load[2]}')
        lines.append('La carga media no es un porcentaje de uso.')
    if not info and not load:
        return ToolResult('cpu', 'Procesador', 'No puedo leer información del procesador.', False)
    lines.append('Fuente: /proc/cpuinfo, /proc/stat y /proc/loadavg')
    return ToolResult('cpu', 'Procesador', '\n'.join(lines))


def _cpu_sample(proc_root):
    first = _read(proc_root / 'stat').splitlines()
    if not first:
        return None
    parts = first[0].split()
    if len(parts) < 5 or parts[0] != 'cpu':
        return None
    try:
        # guest and guest_nice are already included in user/nice.
        times = [int(value) for value in parts[1:9]]
    except ValueError:
        return None
    return sum(times), times[3] + (times[4] if len(times) > 4 else 0)


def system():
    os_release = _read(Path('/etc/os-release'))
    pretty = next((line.split('=', 1)[1].strip('"') for line in os_release.splitlines() if line.startswith('PRETTY_NAME=')), platform.system())
    return ToolResult('system', 'Información del sistema',
                      f'Sistema: {pretty}\nNúcleo: {platform.release()}\nArquitectura: {platform.machine()}\nFuente: /etc/os-release y sistema local')


def datetime_info():
    now = datetime.now().astimezone()
    return ToolResult('host.datetime', 'Fecha y hora',
                      f'Fecha: {now.strftime("%Y-%m-%d")}\n'
                      f'Hora: {now.strftime("%H:%M:%S")}\n'
                      f'Zona: {now.tzname()} ({now.strftime("%z")})\n'
                      'Fuente: reloj del sistema')


def network(proc_root=Path('/proc'), sys_root=Path('/sys')):
    """Local addresses only; no external IP lookup or network traffic."""
    hostname = socket.gethostname()
    addresses = set()
    try:
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            addresses.add(info[4][0])
    except OSError:
        pass
    try:
        # connect() on UDP only asks the kernel for the preferred source address.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1', 9))
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    addresses = {address for address in addresses
                 if address and not address.startswith('127.') and address != '0.0.0.0'}

    interfaces = []
    for device in sorted((sys_root / 'class/net').glob('*')):
        if device.name == 'lo':
            continue
        interfaces.append((device.name, _read(device / 'address'), _read(device / 'operstate')))

    interface = gateway = None
    routes = _read(proc_root / 'net/route').splitlines()
    for line in routes[1:]:
        parts = line.split()
        if len(parts) >= 8 and parts[1] == '00000000':
            interface = parts[0]
            try:
                gateway = socket.inet_ntoa(bytes.fromhex(parts[2])[::-1])
            except (ValueError, OSError):
                gateway = None
            break
    if not addresses and not interfaces:
        return ToolResult('network', 'Red', 'No puedo leer la configuración de red de este equipo.', False)
    lines = [f'Equipo: {hostname}']
    if addresses:
        lines.append('Direcciones IPv4 locales: ' + ', '.join(sorted(addresses)))
    if interface:
        lines.append(f'Interfaz predeterminada: {interface}')
    if gateway and gateway != '0.0.0.0':
        lines.append(f'Puerta de enlace: {gateway}')
    for name, mac, state in interfaces[:8]:
        details = [name]
        if state:
            details.append(state)
        if mac and mac != '00:00:00:00:00:00':
            details.append(mac)
        lines.append('Interfaz: ' + ' · '.join(details))
    if len(interfaces) > 8:
        lines.append(f'Hay {len(interfaces) - 8} interfaces adicionales.')
    lines.append('Fuente: socket local, /proc/net/route y /sys/class/net')
    return ToolResult('network', 'Red', '\n'.join(lines))


def help_text():
    return ToolResult('help', 'Herramientas disponibles',
                      'Puedo consultar el equipo sin descargar otro modelo:\n'
                      '· Temperatura: sensores de CPU/NVMe y zonas térmicas.\n'
                      '· Memoria: RAM total, disponible y en uso.\n'
                      '· Disco: espacio libre y ocupado.\n'
                      '· CPU: modelo, uso aproximado y carga media.\n'
                      '· Red: nombre del equipo, IPv4 local, interfaz y puerta de enlace.\n'
                      '· Hora: fecha, hora y zona horaria local.\n'
                      '· Sistema: versión de Ubuntu, núcleo y arquitectura.\n'
                      '· Descargas: guarda una URL en ~/Downloads con confirmación.\n'
                      '· Abrir archivos: abre un archivo del proyecto con la aplicación predeterminada.\n'
                      '· Proyecto: indexar una carpeta, leer un archivo con «lee el archivo …» '
                      'o ejecutar pruebas con confirmación.\n'
                      '· Agente (🛠): el modelo puede listar, leer, crear, editar o borrar archivos, '
                      'buscar, ejecutar comandos sin shell y consultar la web. Las acciones sensibles '
                      'piden confirmación y el bucle se limita a 4 pasos.\n'
                      '· Tareas: todo.read/todo.write para una lista y task para delegar una '
                      'subtarea acotada de 2 pasos.\n'
                      '· Código: pide una función o programa y Genesys Desktop Agent lo escribirá sin decir que '
                      'necesita hardware. Para probarlo, pide el sandbox: bubblewrap sin red y sin HOME.\n'
                      '· Scripts: el botón «⤓ Descargar script» guarda el código en ~/Downloads; '
                      'script.save también puede hacerlo desde el agente.\n'
                      '· Git: estado, diff, log, ramas, add, commit, push y pull dentro del proyecto, '
                      'con confirmación para las acciones que escriben o usan la red.\n'
                      '· Conversaciones: el botón ☰ abre el historial; el modelo pone un título y '
                      'cada conversación se guarda en ~/.local/share/genesys-da/conversations.\n'
                      'Escribe la pregunta o pulsa un botón. No consulto sensores para el tiempo atmosférico.')


TOOLS = {'temperature': temperatures, 'memory': memory, 'disk': disk, 'cpu': cpu,
         'system': system, 'network': network, 'datetime': datetime_info, 'help': help_text}

FILE_MAX_BYTES = 256 * 1024
FILE_MAX_LINES = 400
SENSITIVE_NAMES = {'.env', '.netrc', '.pgpass', 'id_rsa', 'id_dsa', 'id_ecdsa', 'id_ed25519',
                   'credentials.json', 'secrets.json', 'secrets.yaml', 'secrets.yml', 'config.json'}
SENSITIVE_SUFFIXES = ('.pem', '.key', '.p12', '.pfx', '.keystore', '.jks')


def project_file_request(text):
    """Extract an explicit file-read request; never guess from unrelated prose."""
    value = text.strip()
    patterns = (
        r'(?i)\b(?:lee|leer|muestra(?:me)?|muéstrame|mostrar|abre|abrir|enséñame|ensename)\b[^\n]*?\b(?:archivo|fichero)\s+(.+)$',
        r'(?i)\b(?:contenido|texto)\s+(?:de|del)\s+(?:el\s+)?(?:archivo|fichero)\s+(.+)$',
        r'(?i)\b(?:contenido|texto)\s+(?:de|del)\s+(?:el\s+)?([^\s]+\.(?:py|rs|js|mjs|cjs|ts|tsx|c|h|cpp|cc|cxx|hpp|java|go|php|cs|md|txt|toml|json|yaml|yml|sh|html|css))\b',
        r'(?i)\b(?:lee|leer|muestra(?:me)?|muéstrame|mostrar|abre|abrir)\s+([^\s]+\.(?:py|rs|js|mjs|cjs|ts|tsx|c|h|cpp|cc|cxx|hpp|java|go|php|cs|md|txt|toml|json|yaml|yml|sh|html|css))\b',
    )
    for pattern in patterns:
        match = re.search(pattern, value)
        if not match:
            continue
        candidate = match.group(1).strip().strip('`"\'')
        candidate = re.sub(r'\s+(?:del|de\s+el)\s+proyecto\b.*$', '', candidate, flags=re.I)
        candidate = candidate.rstrip('.,;:!?').strip()
        if candidate:
            return candidate
    return None


def open_request(text):
    """Extract a path from an explicit 'open with the default application' request."""
    value = _fold(text)
    if not _has(value, ('abre', 'abrir', 'lanza', 'lanzar')):
        return None
    if not _has(value, ('aplicacion', 'aplicación', 'sistema', 'escritorio',
                        'editor', 'programa', 'app')):
        return None
    candidate = project_file_request(text)
    if not candidate:
        return None
    candidate = re.sub(
        r'\s+(?:con|en)\s+(?:la|el|su|una|un)?\s*'
        r'(?:aplicacion|aplicación|sistema|escritorio|editor|programa|app).*$',
        '', candidate, flags=re.I)
    return candidate.strip() or None


_FILE_SUFFIXES = {
    'py', 'rs', 'js', 'mjs', 'cjs', 'ts', 'tsx', 'jsx', 'c', 'h', 'cc', 'cpp',
    'cxx', 'hpp', 'hh', 'java', 'go', 'php', 'cs', 'md', 'txt', 'toml', 'json',
    'yaml', 'yml', 'sh', 'bash', 'zsh', 'html', 'css', 'scss', 'sql', 'rb',
    'kt', 'kts', 'swift', 'ini', 'cfg', 'conf', 'xml', 'csv', 'log', 'bat',
    'ps1', 'lua', 'pl', 'r', 'vue', 'svelte', 'make', 'mk',
}
_PATH_TOKEN = r'[^\s,;:]+'
_MULTI_STEP = ('despues', 'luego', 'a continuacion', 'y crea', 'y escribe',
               'y borra', 'y elimina', 'y ejecuta', 'y prueba', 'y corre',
               'y lista', 'y busca')


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '`"\'':
        return value[1:-1]
    return value


def _looks_like_path(value):
    value = _unquote(value)
    if not value or value in ('.', '..'):
        return False
    if '/' in value or '\\' in value:
        return True
    return Path(value).suffix.lower().lstrip('.') in _FILE_SUFFIXES


def _looks_like_dir(value):
    value = _unquote(value)
    if value == '.':
        return True
    if not value or value == '..':
        return False
    if '/' in value or '\\' in value:
        return True
    return ' ' not in value and '.' not in value


def _clean_path(value):
    value = _unquote(value)
    value = re.sub(r'\s+(?:del|de\s+el)\s+proyecto\b.*$', '', value, flags=re.I)
    value = re.sub(r'\s+(?:de\s+la|del)\s+(?:carpeta|directorio)\b.*$', '', value, flags=re.I)
    return value.rstrip('.,;:!?').strip()


def _multi_step(text):
    folded = _fold(text)
    return any(phrase in folded for phrase in _MULTI_STEP)


_WRITE_VERBS = (
    r"(?:crea|crear|créame|creame|haz|hazme|genera|generar|"
    r"genérame|generame|escribe|escribir|escríbeme|escribeme|"
    r"guarda|guardar|guárdame|guardame|añade|anade|añádeme|anademe)"
)
_GREP_VERBS = (
    r"(?:busca|buscar|búscame|buscame|encuentra|encontrar|"
    r"encuéntrame|encuentrame|grep)"
)


def write_request(text):
    """Extract ``(path, content)`` from an explicit create/write request."""
    value = str(text or '').strip()
    if not value or _multi_step(value):
        return None
    if _has(_fold(value), ('sandbox',)):
        return None
    patterns = (
        r'(?i)\b' + _WRITE_VERBS + r'\b[^\n]*?'
        r'\b(?:archivo|fichero)\s+(?P<path>' + _PATH_TOKEN + r')\s+'
        r'(?:con\s+(?:el\s+)?(?:texto|contenido)\s*:?|que\s+(?:contenga|diga)|contenido\s*:)\s*'
        r'(?P<content>.+)$',
        r'(?i)\b' + _WRITE_VERBS + r'\b\s+'
        r'(?P<path>' + _PATH_TOKEN + r')\s+'
        r'(?:con\s+(?:el\s+)?(?:texto|contenido)\s*:?|que\s+contenga)\s*'
        r'(?P<content>.+)$',
        r'(?i)\b(?:escribe|escribir|escríbeme|escribeme)\s+en\s+(?:el\s+)?(?:archivo\s+)?'
        r'(?P<path>' + _PATH_TOKEN + r')\s*:\s*(?P<content>.+)$',
        r'(?i)\b(?:guarda|guardar|guárdame|guardame|escribe|escribir)\s+'
        r'(?:el\s+)?(?:texto|contenido)\s+'
        r'(?P<content>.+?)\s+en\s+(?:el\s+)?(?:archivo\s+)?(?P<path>' + _PATH_TOKEN + r')\s*$',
        r'(?i)\b' + _WRITE_VERBS + r'\b\s+'
        r'(?P<path>' + _PATH_TOKEN + r')\s+con\s+(?P<content>.+)$',
    )
    for pattern in patterns:
        match = re.search(pattern, value, re.S)
        if not match:
            continue
        path = _clean_path(match.group('path'))
        if not _looks_like_path(path):
            continue
        content = _unquote(match.group('content').strip())
        if content:
            return path, content
    return None


def list_request(text):
    """Extract a folder path from an explicit list request."""
    value = str(text or '').strip()
    if not value or _multi_step(value):
        return None
    if _has(_fold(value), ('sandbox',)):
        return None
    folded = _fold(value)
    if not re.search(r'\b(?:lista|listar|listame|muestra|mostrar|muestrame|contenido|que\s+hay)\b',
                     folded):
        return None
    markers = ('carpeta', 'directorio', 'proyecto', 'archivos', 'ficheros', 'contenido')
    if not (_has(folded, markers) or re.search(r'\bque\s+hay\b', folded)):
        return None
    patterns = (
        r'(?i)\b(?:carpeta|directorio)\s+(?P<path>' + _PATH_TOKEN + r')'
        r'(?:\s+(?:del|de\s+el)\s+proyecto)?\s*$',
        r'(?i)\b(?:contenido|lista|listar|muestra|mostrar|enséñame|ensename)\b[^\n]*?'
        r'\b(?:de|en|del)\s+(?:la\s+)?(?:carpeta|directorio)\s+(?P<path>' + _PATH_TOKEN + r')',
        r'(?i)\b(?:qué|que)\s+hay\s+en\s+(?P<path>' + _PATH_TOKEN + r')\s*$',
        r'(?i)\b(?:contenido|lista|listar|muestra|mostrar)\s+(?:de|del)\s+'
        r'(?P<path>' + _PATH_TOKEN + r')\s*$',
    )
    explicit = False
    for pattern in patterns:
        match = re.search(pattern, value)
        if not match:
            continue
        explicit = True
        path = _clean_path(match.group('path'))
        if path.lower() in ('proyecto', 'proyectos', 'archivos', 'ficheros'):
            return '.'
        if _looks_like_dir(path):
            return path
    return None if explicit else '.'


def grep_request(text):
    """Extract ``(pattern, path)`` from an explicit project search request."""
    value = str(text or '').strip()
    if not value or _multi_step(value):
        return None
    if _has(_fold(value), ('sandbox',)):
        return None
    folded = _fold(value)
    if not re.search(r'\b(?:busca|buscar|buscame|encuentra|encontrar|encuentrame|grep)\b',
                     folded):
        return None
    if (_has(folded, ('internet', 'google', 'online', 'navegador'))
            or re.search(r'\ben\s+(?:la\s+)?web\b', folded)):
        return None
    match = re.search(
        r'(?i)\b' + _GREP_VERBS + r'\s+'
        r'(?P<pattern>.+?)\s+en\s+(?P<rest>.+)$', value)
    if not match:
        return None
    pattern = _unquote(match.group('pattern').strip())
    if not pattern:
        return None
    rest = match.group('rest').strip()
    rest = re.sub(r'(?i)^(?:los\s+|las\s+)?(?:archivos|ficheros)\s+(?:de|del|en)\s+', '', rest)
    rest = re.sub(r'(?i)^(?:el\s+)?(?:proyecto|proyectos)\b\s*', '', rest)
    rest = re.sub(r'(?i)^(?:la\s+)?(?:carpeta|directorio)\b\s*', '', rest)
    path = _clean_path(rest)
    if not path or path.lower() in ('proyecto', 'proyectos', 'archivos', 'ficheros'):
        path = '.'
    if not (_looks_like_dir(path) or _looks_like_path(path)):
        return None
    return pattern, path


_COUNT_PHRASES = (
    'cuantos archivos', 'cuantos ficheros', 'cuantos elementos',
    'numero de archivos', 'numero de ficheros', 'numero de elementos',
    'contar archivos', 'contar ficheros', 'contar los archivos',
    'cuenta archivos', 'cuenta los archivos', 'cuenta los ficheros',
)
_ANALYZE_VERBS = ('analiza', 'analizar', 'analisis', 'resumen', 'resume',
                  'inspecciona', 'inspeccionar')
_ABS_PATH_RE = re.compile(r'(?P<path>/(?:[^\s,;:()]+))')


def folder_request(text):
    """Extract ``(path, mode)`` from an explicit folder analysis/count request."""
    value = str(text or '').strip()
    if not value or _multi_step(value):
        return None
    folded = _fold(value)
    if _has(folded, ('sandbox',)):
        return None
    if _has(folded, ('internet', 'google', 'online', 'navegador')):
        return None
    if _has(folded, ('script', 'programa', 'codigo', 'bash', 'python')):
        return None
    count = any(phrase in folded for phrase in _COUNT_PHRASES)
    analyze = _has(folded, _ANALYZE_VERBS)
    if not (count or analyze):
        return None
    path = None
    match = _ABS_PATH_RE.search(value)
    if match:
        path = _unquote(match.group('path')).rstrip('.,;:!?')
    else:
        match = re.search(
            r'(?i)\b(?:carpeta|directorio|proyecto)\s+(?P<path>[^\s,;:]+)', value)
        if match:
            candidate = _clean_path(match.group('path'))
            if candidate.lower() not in ('del', 'de', 'el', 'la', 'los', 'las'):
                path = candidate
    if path is not None and not (Path(path).is_absolute() or _looks_like_dir(path)):
        path = None
    if path is None and not _has(folded, ('carpeta', 'directorio', 'proyecto')):
        return None
    return path, ('count' if count else 'analyze')


MAP_NOISE = ('archivo', 'archivos', 'fichero', 'ficheros', 'carpeta', 'carpetas',
             'directorio', 'temperatura', 'memoria', 'ram', 'disco', 'almacenamiento',
             'cpu', 'procesador', 'red', 'ip', 'wifi', 'sistema', 'hora', 'fecha',
             'reloj', 'codigo', 'programa', 'funcion', 'imagen', 'foto', 'tarea',
             'herramienta', 'conversacion', 'mensaje', 'texto', 'proyecto', 'mapa',
             'terminal', 'calculadora', 'puerta', 'pelicula', 'noticias', 'navegador',
             'escritorio', 'chiste', 'cancion', 'video', 'juego', 'correo', 'email',
             'documento', 'pdf', 'musica', 'clima', 'tiempo', 'trafico', 'horario',
             'vuelo', 'tren', 'autobus')


def git_request(text):
    """Deterministic read-only Git requests; writes go through the agent."""
    value = _fold(text)
    if not _has(value, ('git', 'repositorio', 'repo')):
        return None
    if _has(value, ('status', 'estado', 'staged', 'staging')):
        return 'git.status'
    if _has(value, ('diff', 'diferencia', 'diferencias', 'cambios')):
        return 'git.diff'
    if _has(value, ('log', 'historial', 'commits')):
        return 'git.log'
    if _has(value, ('rama', 'ramas', 'branch')):
        return 'git.branch'
    return None


def map_request(text):
    """Extract a place from an explicit request to show a map."""
    value = str(text or '').strip()
    patterns = (
        r'(?i)\b(?:ver|mu[eé]strame|muestrame|ens[eé][nñ]ame|ensename|mostrar)\s+(.+?)\s+en\s+(?:el\s+)?mapa\b',
        r'(?i)\b(?:ens[eé][nñ]ame|ensename|ens[eé][nñ]eme|mu[eé]strame|muestrame|mu[eé]streme|muestra)\s+(?:el\s+|un\s+|una\s+)?(?:mapa\s+(?:de\s+|del\s+)?)?(.+)$',
        r'(?i)\bmapa\s+(?:de\s+|del\s+)?(.+)$',
        r'(?i)\b(?:d[oó]nde|donde)\s+(?:est[aá]|esta|queda|se\s+encuentra)\s+(.+)$',
        r'(?i)\b(?:c[oó]mo|como)\s+llegar\s+a\s+(.+)$',
        r'(?i)^(.+?)\s+en\s+(?:el\s+)?mapa\b',
    )
    for pattern in patterns:
        match = re.search(pattern, value)
        if not match:
            continue
        place = match.group(1).strip().strip('¿?.,;:!¡"“”\'`')
        place = re.sub(
            r'\s+(?:en|con)\s+(?:google\s*maps|openstreetmap|open\s*street\s*map|osm|el\s+mapa|la\s+app|la\s+aplicaci[oó]n).*$',
            '', place, flags=re.I).strip()
        place = re.sub(r'\s+por\s+favor$', '', place, flags=re.I).strip()
        place = re.sub(r'^(?:el|la|los|las|un|una)\s+', '', place, flags=re.I).strip()
        place = re.sub(r'^mapa\s+(?:de\s+|del\s+)?', '', place, flags=re.I).strip()
        if not place or len(place) > 120:
            continue
        if _has(_fold(place), MAP_NOISE):
            continue
        return place
    return None


def _project_file(project, candidate):
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('La carpeta del proyecto no es válida')
    cleaned = candidate.strip().strip('`"\'')
    if not cleaned:
        raise ValueError('No se indicó ningún archivo')
    path = Path(cleaned)
    candidate = path if path.is_absolute() else root / path
    try:
        target = candidate.resolve(strict=True)
    except OSError:
        raise ValueError(f'No encuentro el archivo «{cleaned}» dentro del proyecto') from None
    if target != root and root not in target.parents:
        raise ValueError('La ruta queda fuera del proyecto seleccionado')
    if not target.is_file():
        raise ValueError(f'«{cleaned}» no es un archivo legible')
    name = target.name.lower()
    if name in SENSITIVE_NAMES or name.endswith(SENSITIVE_SUFFIXES):
        raise ValueError('Ese archivo puede contener credenciales; no lo muestro desde el chat')
    return root, target


def read_project_file(project, request, max_bytes=FILE_MAX_BYTES, max_lines=FILE_MAX_LINES):
    """Read a bounded text file inside the selected project; never follow it outside."""
    try:
        root, target = _project_file(project, request)
    except (OSError, ValueError) as exc:
        return ToolResult('project_read', 'Archivo del proyecto', str(exc), False)
    try:
        with target.open('rb') as handle:
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        return ToolResult('project_read', 'Archivo del proyecto',
                          f'No puedo leer {target.name}: {exc.strerror or exc}', False)
    truncated = len(data) > max_bytes
    data = data[:max_bytes]
    if b'\0' in data[:8192]:
        return ToolResult('project_read', 'Archivo del proyecto',
                          f'{target.relative_to(root)} parece un archivo binario; no lo muestro.', False)
    text = data.decode('utf-8', errors='replace')
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    numbered = '\n'.join(f'{index:>4}  {line}' for index, line in enumerate(lines, 1))
    note = f'\n\n… contenido truncado a {max_bytes // 1024} KiB / {max_lines} líneas.' if truncated else ''
    return ToolResult('project_read', 'Archivo del proyecto',
                      f'Archivo: {target.relative_to(root)}\nFuente: {target}\n\n{numbered or "(vacío)"}{note}')


IGNORED_DIRS = {'target', 'node_modules', 'vendor', 'dist', 'build', 'venv',
                '__pycache__', '.git'}
MAX_WRITE_BYTES = 256 * 1024
MAX_SEARCH_FILES = 200
MAX_SEARCH_BYTES = 8 * 1024 * 1024
ANALYZE_MAX_FILES = 20000
ANALYZE_MAX_SECONDS = 10


def _project_root(project):
    if project is None:
        raise ValueError('Selecciona primero una carpeta de proyecto')
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('La carpeta del proyecto no es válida')
    return root


def _inside(root, target):
    return target == root or root in target.parents


def _project_target(project, relative, must_exist=True, allow_root=False):
    root = _project_root(project)
    cleaned = str(relative if relative is not None else '.').strip().strip('`"\'')
    if not cleaned:
        cleaned = '.'
    path = Path(cleaned)
    if '..' in path.parts:
        raise ValueError('La ruta no puede salir del proyecto seleccionado')
    candidate = path if path.is_absolute() else root / path
    if must_exist:
        target = candidate.resolve(strict=True)
        if not _inside(root, target):
            raise ValueError('La ruta queda fuera del proyecto seleccionado')
        if not allow_root and target == root:
            raise ValueError('Selecciona un archivo o una subcarpeta')
        return root, target
    probe = candidate
    while not probe.exists():
        if probe == root:
            break
        probe = probe.parent
    resolved = probe.resolve(strict=True)
    if not _inside(root, resolved):
        raise ValueError('La ruta queda fuera del proyecto seleccionado')
    return root, candidate


def _atomic_write_text(target, text):
    data = text.encode('utf-8')
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o644
    if target.exists() and target.is_file():
        mode = target.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(prefix='.genesys-da-', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
        directory = os.open(target.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def list_project(project, path='.'):
    try:
        root, target = _project_target(project, path, must_exist=True, allow_root=True)
        if not target.is_dir():
            return ToolResult('fs.list', 'Listado', f'«{path}» no es una carpeta', False)
        entries = []
        for entry in sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))[:200]:
            try:
                if entry.is_dir():
                    entries.append(f'dir\t{entry.name}')
                elif entry.is_file():
                    entries.append(f'file\t{entry.name}\t{entry.stat().st_size}')
                else:
                    entries.append(f'otro\t{entry.name}')
            except OSError:
                entries.append(f'?\t{entry.name}')
    except (OSError, ValueError) as exc:
        return ToolResult('fs.list', 'Listado', str(exc), False)
    return ToolResult('fs.list', 'Listado',
                      f'Carpeta: {target.relative_to(root)}\n' + ('\n'.join(entries) if entries else '(vacía)'))


def glob_project(project, pattern):
    try:
        root = _project_root(project)
        if not pattern or Path(pattern).is_absolute() or '..' in Path(pattern).parts:
            raise ValueError('Patrón no válido')
        matches = []
        for item in root.glob(pattern):
            relative = item.relative_to(root)
            if any(part in IGNORED_DIRS or part.startswith('.') for part in relative.parts):
                continue
            try:
                resolved = item.resolve(strict=True)
            except OSError:
                continue
            if not _inside(root, resolved):
                continue
            matches.append(str(relative))
            if len(matches) >= 200:
                break
    except (OSError, ValueError) as exc:
        return ToolResult('fs.glob', 'Coincidencias', str(exc), False)
    return ToolResult('fs.glob', 'Coincidencias',
                      f'Patrón: {pattern}\n' + ('\n'.join(matches) if matches else '(sin coincidencias)'))


def _text_files(base, root):
    if base.is_file():
        candidates = [base]
    else:
        candidates = []
        for current, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = [name for name in sorted(dirs)
                       if name not in IGNORED_DIRS and not name.startswith('.')]
            for name in sorted(names):
                if not name.startswith('.'):
                    candidates.append(Path(current) / name)
    files = []
    total = 0
    for item in candidates:
        try:
            resolved = item.resolve(strict=True)
        except OSError:
            continue
        if not item.is_file() or not _inside(root, resolved):
            continue
        try:
            size = item.stat().st_size
        except OSError:
            continue
        if size > FILE_MAX_BYTES:
            continue
        if total + size > MAX_SEARCH_BYTES:
            break
        total += size
        files.append(item)
        if len(files) >= MAX_SEARCH_FILES:
            break
    return files


def grep_project(project, pattern, path='.', case_sensitive=False, max_results=80, cancelled=None):
    try:
        root, target = _project_target(project, path, must_exist=True, allow_root=True)
        if len(pattern) > 500:
            raise ValueError('El patrón supera 500 caracteres')
        regex = re.compile(pattern, 0 if case_sensitive else re.I)
    except (re.error, OSError, ValueError) as exc:
        return ToolResult('fs.grep', 'Búsqueda', f'Patrón no válido: {exc}', False)
    hits = []
    for item in _text_files(target, root):
        if cancelled and cancelled.is_set():
            return ToolResult('fs.grep', 'Búsqueda', 'Búsqueda cancelada.', False)
        try:
            data = item.read_bytes()
        except OSError:
            continue
        if b'\0' in data[:8192]:
            continue
        text = data.decode('utf-8', errors='replace')
        for number, line in enumerate(text.splitlines(), 1):
            if cancelled and cancelled.is_set():
                return ToolResult('fs.grep', 'Búsqueda', 'Búsqueda cancelada.', False)
            if regex.search(line):
                hits.append(f'{item.relative_to(root)}:{number}: {line.strip()[:240]}')
                if len(hits) >= max_results:
                    break
        if len(hits) >= max_results:
            break
    return ToolResult('fs.grep', 'Búsqueda',
                      f'Patrón: {pattern}\n' + ('\n'.join(hits) if hits else '(sin coincidencias)'))


def _human_size(value):
    value = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{int(value)} B' if unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024
    return f'{value:.1f} TiB'


def _analysis_target(path, allowed_root=None):
    target = Path(path).expanduser()
    try:
        target = target.resolve(strict=True)
    except OSError:
        raise ValueError(f'No encuentro la carpeta «{path}»') from None
    if not target.is_dir():
        raise ValueError(f'«{path}» no es una carpeta')
    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve(strict=True)
        if not _inside(root, target):
            raise ValueError('La ruta queda fuera del proyecto seleccionado')
    else:
        home = Path.home().resolve()
        if target != home and home not in target.parents:
            raise ValueError('Solo analizo carpetas dentro de tu carpeta personal')
    return target


def analyze_path(path, allowed_root=None, mode='analyze',
                 max_files=ANALYZE_MAX_FILES, max_seconds=ANALYZE_MAX_SECONDS):
    """Summarize or count a folder without reading file contents."""
    tool = 'fs.count' if mode == 'count' else 'fs.analyze'
    title = 'Conteo de archivos' if mode == 'count' else 'Análisis de carpeta'
    try:
        target = _analysis_target(path, allowed_root)
    except (OSError, ValueError) as exc:
        return ToolResult(tool, title, str(exc), False)
    started = time.monotonic()
    files = dirs = total = 0
    extensions = {}
    truncated = False
    for current, names, filenames in os.walk(target, followlinks=False):
        names[:] = [name for name in sorted(names)
                    if name not in IGNORED_DIRS and not name.startswith('.')]
        dirs += len(names)
        for name in sorted(filenames):
            if name.startswith('.'):
                continue
            item = Path(current) / name
            if item.is_symlink():
                continue
            if files >= max_files or time.monotonic() - started > max_seconds:
                truncated = True
                break
            files += 1
            try:
                total += item.stat().st_size
            except OSError:
                pass
            suffix = item.suffix.lower().lstrip('.') or '(sin extensión)'
            extensions[suffix] = extensions.get(suffix, 0) + 1
        if truncated:
            break
    lines = [
        f'Carpeta: {target}',
        f'Archivos: {files}',
        f'Carpetas: {dirs}',
        f'Tamaño: {_human_size(total)}',
    ]
    if mode != 'count' and extensions:
        top = sorted(extensions.items(), key=lambda item: (-item[1], item[0]))[:8]
        lines.append('Extensiones: ' + ', '.join(f'{ext} ({count})' for ext, count in top))
    if truncated:
        lines.append(f'Análisis truncado a {max_files} archivos o {max_seconds} segundos.')
    return ToolResult(tool, title, '\n'.join(lines))


def write_project_file(project, path, content, max_bytes=MAX_WRITE_BYTES):
    if not isinstance(content, str):
        return ToolResult('fs.write', 'Archivo escrito', 'El contenido debe ser texto', False)
    try:
        root, target = _project_target(project, path, must_exist=False)
        if target.is_dir():
            raise ValueError('La ruta es una carpeta, no un archivo')
        data = content.encode('utf-8')
        if len(data) > max_bytes:
            raise ValueError(f'El contenido supera {max_bytes // 1024} KiB')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not _inside(root, target.parent.resolve(strict=True)):
            raise ValueError('La ruta queda fuera del proyecto seleccionado')
        _atomic_write_text(target, content)
        return ToolResult('fs.write', 'Archivo escrito',
                          f'Archivo: {target.relative_to(root)}\nBytes: {len(data)}')
    except (OSError, ValueError) as exc:
        return ToolResult('fs.write', 'Archivo escrito', str(exc), False)


def edit_project_file(project, path, old, new, max_bytes=MAX_WRITE_BYTES):
    if not isinstance(old, str) or not old:
        return ToolResult('fs.edit', 'Archivo editado', 'Falta el texto a reemplazar', False)
    if not isinstance(new, str):
        return ToolResult('fs.edit', 'Archivo editado', 'El reemplazo debe ser texto', False)
    try:
        root, target = _project_file(project, path)
        if target.stat().st_size > max_bytes:
            raise ValueError(f'El archivo supera {max_bytes // 1024} KiB')
        data = target.read_bytes()
        text = data.decode('utf-8')
        count = text.count(old)
        if count != 1:
            raise ValueError(f'El texto aparece {count} veces; debe aparecer exactamente una')
        updated = text.replace(old, new, 1)
        if len(updated.encode('utf-8')) > max_bytes:
            raise ValueError(f'El resultado supera {max_bytes // 1024} KiB')
        _atomic_write_text(target, updated)
        return ToolResult('fs.edit', 'Archivo editado',
                          f'Archivo: {target.relative_to(root)}\nReemplazos: 1')
    except (OSError, UnicodeError, ValueError) as exc:
        return ToolResult('fs.edit', 'Archivo editado', str(exc), False)


def open_project_path(project, path):
    try:
        root, target = _project_file(project, path)
        if shutil.which('xdg-open') is None:
            raise ValueError('xdg-open no está disponible')
        subprocess.Popen(['xdg-open', str(target)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return ToolResult('fs.open', 'Archivo abierto',
                          f'Abierto con la aplicación predeterminada: {target.relative_to(root)}')
    except (OSError, ValueError) as exc:
        return ToolResult('fs.open', 'Archivo abierto', str(exc), False)


def delete_project_file(project, path):
    try:
        root, target = _project_file(project, path)
        size = target.stat().st_size
        target.unlink()
        return ToolResult('fs.delete', 'Archivo eliminado',
                          f'Archivo: {target.relative_to(root)}\nBytes: {size}')
    except (OSError, ValueError) as exc:
        return ToolResult('fs.delete', 'Archivo eliminado', str(exc), False)


def preview(tool, args, project):
    """Human-readable detail for the confirmation dialog."""
    if tool == 'fs.write':
        path, content = args.get('path', ''), args.get('content', '')
        try:
            root, target = _project_target(project, path, must_exist=False)
        except (OSError, ValueError) as exc:
            return str(exc)
        if target.exists() and target.is_file():
            size = target.stat().st_size
            if size > MAX_WRITE_BYTES:
                return (f'Reemplazar {path} ({size} bytes). El archivo es demasiado grande '
                        f'para mostrar el diff; se guardará el nuevo contenido tras confirmar.')
            old = target.read_text(encoding='utf-8', errors='replace').splitlines()
            diff = list(difflib.unified_diff(old, str(content).splitlines(),
                                             fromfile='actual', tofile='nuevo', lineterm=''))
            return '\n'.join(diff[:120]) or '(sin cambios)'
        return f'Crear {path} ({len(str(content).encode("utf-8"))} bytes)\n\n' + str(content)[:1200]
    if tool == 'fs.edit':
        path, old, new = args.get('path', ''), args.get('old', ''), args.get('new', '')
        try:
            root, target = _project_file(project, path)
            if target.stat().st_size > MAX_WRITE_BYTES:
                return (f'{path}: el archivo supera {MAX_WRITE_BYTES // 1024} KiB; '
                        f'no se muestra el diff completo.')
            text = target.read_text(encoding='utf-8', errors='replace')
            updated = text.replace(old, new, 1)
            diff = list(difflib.unified_diff(text.splitlines(), updated.splitlines(),
                                             fromfile='actual', tofile='nuevo', lineterm=''))
            return f'{path}\n' + ('\n'.join(diff[:120]) or '(sin cambios)')
        except (OSError, ValueError) as exc:
            return str(exc)
    if tool == 'fs.delete':
        path = args.get('path', '')
        try:
            root, target = _project_file(project, path)
            return f'Se eliminará {path} ({target.stat().st_size} bytes).'
        except (OSError, ValueError) as exc:
            return str(exc)
    if tool == 'fs.open':
        path = args.get('path', '')
        try:
            root, target = _project_file(project, path)
            return f'Se abrirá con la aplicación predeterminada: {path}\nFuente: {target}'
        except (OSError, ValueError) as exc:
            return str(exc)
    if tool == 'shell.run':
        return f'Carpeta: {project}\nComando: {args.get("command", "")}'
    if tool == 'sandbox.run':
        code = str(args.get('code', ''))
        stdin_text = str(args.get('stdin', ''))
        return ('Ejecutar Python en sandbox: sin red, HOME oculto, sistema de solo lectura.\n\n'
                + code[:1200] + ('\n\nEntrada:\n' + stdin_text[:400] if stdin_text else ''))
    if tool == 'web.fetch':
        return f'URL: {args.get("url", "")}'
    if tool == 'web.search':
        return f'Búsqueda: {args.get("query", "")}'
    if tool == 'web.download':
        return (f'Descargar a ~/Downloads: {args.get("url", "")}\n'
                f'Nombre: {args.get("filename", "") or "(derivado de la URL)"}')
    if tool == 'git.add':
        paths = args.get('paths', '')
        return (f'Carpeta Git: {project}\n'
                f'Añadir: {"todo (-A)" if args.get("all") or not paths else paths}')
    if tool == 'git.commit':
        return f'Carpeta Git: {project}\nCommit: {args.get("message", "")}'
    if tool == 'git.push':
        return (f'Carpeta Git: {project}\nPush: '
                f'{args.get("remote", "") or "(remoto por defecto)"} '
                f'{args.get("branch", "") or "(rama actual)"}')
    if tool == 'git.pull':
        return f'Carpeta Git: {project}\nPull --ff-only desde el remoto por defecto.'
    if tool == 'script.save':
        content = str(args.get('content', ''))
        return (f'Guardar script en ~/Downloads: '
                f'{args.get("filename", "") or "(nombre automático)"}\n'
                f'Lenguaje: {args.get("language", "") or "(inferido)"}\n'
                f'Bytes: {len(content.encode("utf-8"))}\n\n{content[:1200]}')
    if tool == 'project.tests':
        try:
            command = project_test_command(project)
            return f'Carpeta: {project}\nComando: {shlex.join(command)}'
        except (OSError, ValueError) as exc:
            return str(exc)
    return json.dumps(args, ensure_ascii=False)[:1200]


def project_test_command(project, request=''):
    """Return a fixed test runner for a selected folder; never parse shell input."""
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Selecciona una carpeta de proyecto válida')
    intent = _fold(request)
    explicit_python = 'python' in intent
    explicit_rust = 'rust' in intent or 'cargo' in intent
    explicit_node = 'npm' in intent or 'node' in intent or 'javascript' in intent
    if (explicit_rust or not (explicit_python or explicit_node)) and (root / 'Cargo.toml').is_file():
        program = shutil.which('cargo')
        if not program:
            raise ValueError('Cargo no está instalado o no está en PATH')
        return [program, 'test', '--locked', '--offline', '--', '--test-threads=1']
    if (explicit_python or not (explicit_rust or explicit_node)) and any((root / p).exists() for p in ('pyproject.toml', 'setup.py', 'tests')):
        return [sys.executable, '-m', 'unittest', 'discover']
    if (explicit_node or not (explicit_python or explicit_rust)) and (root / 'package.json').is_file():
        program = shutil.which('npm')
        if not program:
            raise ValueError('npm no está instalado o no está en PATH')
        return [program, 'test']
    raise ValueError('No encuentro pruebas compatibles de Rust, Python o Node en esta carpeta')


def run_project_tests(argv, project, cancelled, timeout=60, max_output=32768):
    """Execute a previously confirmed fixed argv, with bounded output and time."""
    if cancelled.is_set():
        return ToolResult('project_tests', 'Pruebas del proyecto', 'Pruebas canceladas antes de iniciar.', False)
    try:
        root = Path(project).resolve(strict=True)
    except OSError as exc:
        return ToolResult('project_tests', 'Pruebas del proyecto', f'La carpeta ya no está disponible: {exc}', False)
    safe_env = {key: value for key, value in os.environ.items()
                if key in ('HOME', 'PATH', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'TERM', 'CARGO_HOME', 'RUSTUP_HOME')}
    try:
        process = subprocess.Popen(argv, cwd=root, env=safe_env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        return ToolResult('project_tests', 'Pruebas del proyecto', f'No se pudo iniciar: {exc}', False)
    output = bytearray()
    truncated = False
    end = time.monotonic() + timeout
    reason = None
    selector = selectors.DefaultSelector()
    try:
        selector.register(process.stdout, selectors.EVENT_READ)
        while selector.get_map():
            if cancelled.is_set():
                reason = 'canceladas por el usuario'
                break
            if time.monotonic() >= end:
                reason = f'interrumpidas tras {timeout} segundos'
                break
            for key, _ in selector.select(timeout=0.2):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    break
                remaining = max_output - len(output)
                output.extend(chunk[:max(0, remaining)])
                truncated |= len(chunk) > remaining
        if reason:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            code = process.wait(timeout=2 if reason else max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            reason = reason or f'interrumpidas tras {timeout} segundos'
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = process.wait()
        if reason:
            # The parent can exit on SIGTERM while a child keeps running.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        selector.close()
        process.stdout.close()
    summary = f'Estado: {reason}' if reason else f'Código de salida: {code}'
    content = output.decode('utf-8', errors='replace').strip() or '(sin salida)'
    if truncated:
        content += '\n… salida truncada.'
    return ToolResult('project_tests', 'Pruebas del proyecto',
                      f'Carpeta: {root}\n{summary}\n\n{content}', reason is None and code == 0)


def run_command(project, command, cancelled=None, timeout=60, max_output=32768):
    """Run one argv (no shell) inside the project after explicit confirmation."""
    cancel = cancelled or threading.Event()
    if cancel.is_set():
        return ToolResult('shell.run', 'Comando', 'Comando cancelado antes de iniciar.', False)
    try:
        root = _project_root(project)
    except (OSError, ValueError) as exc:
        return ToolResult('shell.run', 'Comando', str(exc), False)
    if not isinstance(command, str) or not command.strip():
        return ToolResult('shell.run', 'Comando', 'Falta el comando', False)
    if any(token in command for token in ('|', '&&', '||', ';', '>', '<', '`', '$(')):
        return ToolResult('shell.run', 'Comando',
                          'No uso un shell libre: ejecuta un comando sin tuberías, redirecciones ni encadenamientos.', False)
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        return ToolResult('shell.run', 'Comando', f'Comando no válido: {exc}', False)
    if not argv:
        return ToolResult('shell.run', 'Comando', 'Falta el comando', False)
    safe_env = {key: value for key, value in os.environ.items()
                if key in ('HOME', 'PATH', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'TERM', 'CARGO_HOME', 'RUSTUP_HOME')}
    try:
        process = subprocess.Popen(argv, cwd=root, env=safe_env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        return ToolResult('shell.run', 'Comando', f'No se pudo iniciar: {exc}', False)
    output = bytearray()
    truncated = False
    end = time.monotonic() + timeout
    reason = None
    selector = selectors.DefaultSelector()
    try:
        selector.register(process.stdout, selectors.EVENT_READ)
        while selector.get_map():
            if cancel.is_set():
                reason = 'cancelado por el usuario'
                break
            if time.monotonic() >= end:
                reason = f'interrumpido tras {timeout} segundos'
                break
            for key, _ in selector.select(timeout=0.2):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    break
                remaining = max_output - len(output)
                output.extend(chunk[:max(0, remaining)])
                truncated |= len(chunk) > remaining
        if reason:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            code = process.wait(timeout=2 if reason else max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            reason = reason or f'interrumpido tras {timeout} segundos'
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = process.wait()
        if reason:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        selector.close()
        process.stdout.close()
    summary = f'Estado: {reason}' if reason else f'Código de salida: {code}'
    content = output.decode('utf-8', errors='replace').strip() or '(sin salida)'
    if truncated:
        content += '\n… salida truncada.'
    return ToolResult('shell.run', 'Comando',
                      f'Carpeta: {root}\nComando: {shlex.join(argv)}\n{summary}\n\n{content}',
                      reason is None and code == 0)


GIT_MAX_OUTPUT = 32768


def _git_env():
    keys = ('HOME', 'PATH', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'TERM')
    env = {key: value for key, value in os.environ.items() if key in keys}
    env['GIT_TERMINAL_PROMPT'] = '0'
    env['GIT_PAGER'] = 'cat'
    env.setdefault('GIT_SSH_COMMAND', 'ssh -o BatchMode=yes -o ConnectTimeout=10')
    return env


def _run_git(project, args, name, cancelled=None, timeout=30):
    try:
        root = _project_root(project)
    except (OSError, ValueError) as exc:
        return ToolResult(name, 'Git', str(exc), False)
    if cancelled and cancelled.is_set():
        return ToolResult(name, 'Git', 'Operación Git cancelada.', False)
    try:
        result = subprocess.run(['git', *args], cwd=root, capture_output=True,
                                text=True, timeout=timeout, check=False, env=_git_env())
    except (OSError, subprocess.SubprocessError) as exc:
        return ToolResult(name, 'Git', f'No se pudo ejecutar git: {exc}', False)
    output = (result.stdout + result.stderr).strip() or '(sin salida)'
    truncated = len(output) > GIT_MAX_OUTPUT
    if truncated:
        output = output[:GIT_MAX_OUTPUT] + '\n… salida truncada.'
    return ToolResult(name, 'Git',
                      f'Carpeta: {root}\nComando: git {shlex.join(args)}\n'
                      f'Código: {result.returncode}\n\n{output}',
                      result.returncode == 0)


def git_status(project, cancelled=None):
    return _run_git(project, ['status', '--short', '--branch'], 'git.status', cancelled)


def git_diff(project, path='', cancelled=None):
    args = ['diff', '--stat', '--patch']
    if path:
        try:
            root, target = _project_target(project, path, must_exist=True, allow_root=True)
        except (OSError, ValueError) as exc:
            return ToolResult('git.diff', 'Git', str(exc), False)
        args += ['--', str(target.relative_to(root))]
    return _run_git(project, args, 'git.diff', cancelled)


def git_log(project, limit=10, cancelled=None):
    try:
        limit = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        limit = 10
    return _run_git(project, ['log', '--oneline', '--decorate', '-n', str(limit)],
                    'git.log', cancelled)


def git_branch(project, cancelled=None):
    return _run_git(project, ['branch', '-vv'], 'git.branch', cancelled)


def git_add(project, paths='', all_files=False, cancelled=None):
    if all_files:
        return _run_git(project, ['add', '-A'], 'git.add', cancelled)
    if isinstance(paths, str):
        paths = [part.strip() for part in re.split(r'[,\n]', paths) if part.strip()]
    elif not isinstance(paths, (list, tuple)):
        paths = []
    paths = [str(path) for path in paths if str(path).strip()]
    if not paths:
        return _run_git(project, ['add', '-A'], 'git.add', cancelled)
    try:
        root = _project_root(project)
        relative = []
        for path in paths:
            _, target = _project_target(project, path, must_exist=True, allow_root=True)
            relative.append(str(target.relative_to(root)))
    except (OSError, ValueError) as exc:
        return ToolResult('git.add', 'Git', str(exc), False)
    return _run_git(project, ['add', '--', *relative], 'git.add', cancelled)


def git_commit(project, message, cancelled=None):
    if not isinstance(message, str) or not message.strip():
        return ToolResult('git.commit', 'Git', 'Falta el mensaje del commit.', False)
    message = message.strip()
    if len(message) > 500:
        return ToolResult('git.commit', 'Git', 'El mensaje supera 500 caracteres.', False)
    return _run_git(project, ['commit', '-m', message], 'git.commit', cancelled)


def git_push(project, remote='', branch='', cancelled=None):
    values = [value for value in (remote, branch) if value]
    for value in values:
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9._/-]+', value):
            return ToolResult('git.push', 'Git', 'Remoto o rama no válidos.', False)
    return _run_git(project, ['push', *values], 'git.push', cancelled, timeout=120)


def git_pull(project, cancelled=None):
    return _run_git(project, ['pull', '--ff-only'], 'git.pull', cancelled, timeout=120)


SANDBOX_MAX_CODE = 64 * 1024
SANDBOX_MAX_OUTPUT = 32768
_SANDBOX_SUPPORT = None


def sandbox_request(text):
    """Extract code from an explicit sandbox request, if present."""
    if 'sandbox' not in _fold(text):
        return None
    fenced = re.search(r'```(?:python|py)?\s*\n(.*?)```', text, re.S | re.I)
    if fenced:
        code = fenced.group(1).strip()
        return code or None
    inline = re.search(r'(?:sandbox|c[oó]digo)[^:\n]*:\s*(.+)$', text, re.S | re.I)
    if inline:
        code = inline.group(1).strip()
        return code or None
    return None


def sandbox_supported():
    global _SANDBOX_SUPPORT
    if _SANDBOX_SUPPORT is not None:
        return _SANDBOX_SUPPORT
    bwrap = shutil.which('bwrap')
    if not bwrap:
        _SANDBOX_SUPPORT = False
        return False
    try:
        result = subprocess.run(
            [bwrap, '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
             '--unshare-net', '--unshare-pid', '--die-with-parent', '/bin/true'],
            capture_output=True, timeout=3)
        _SANDBOX_SUPPORT = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _SANDBOX_SUPPORT = False
    return _SANDBOX_SUPPORT


def sandbox_run(code, stdin_text='', timeout=10):
    """Run Python inside bubblewrap: no network, no HOME, read-only system, temp workdir."""
    if not isinstance(code, str) or not code.strip():
        return ToolResult('sandbox.run', 'Sandbox', 'Falta el código Python', False)
    if len(code.encode('utf-8')) > SANDBOX_MAX_CODE:
        return ToolResult('sandbox.run', 'Sandbox', 'El código supera 64 KiB', False)
    bwrap = shutil.which('bwrap')
    if not bwrap:
        return ToolResult('sandbox.run', 'Sandbox',
                          'Falta bubblewrap; no ejecuto código sin sandbox.', False)
    if not sandbox_supported():
        return ToolResult('sandbox.run', 'Sandbox',
                          'El sandbox no está disponible en esta sesión: el sistema '
                          'bloquea los namespaces de usuario de bubblewrap.', False)
    try:
        timeout = max(1, min(int(timeout or 10), 15))
    except (TypeError, ValueError):
        timeout = 10
    work = tempfile.mkdtemp(prefix='genesys-da-sandbox-')
    process = None
    selector = None
    try:
        (Path(work) / 'main.py').write_text(code, encoding='utf-8')
        args = [
            bwrap, '--ro-bind', '/', '/', '--tmpfs', '/home', '--tmpfs', '/root',
            '--tmpfs', '/run',
            '--tmpfs', '/tmp', '--bind', work, '/tmp/work', '--chdir', '/tmp/work',
            '--unshare-net', '--unshare-pid', '--unshare-ipc', '--unshare-uts',
            '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
            '--clearenv',
            '--setenv', 'PATH', '/usr/bin:/bin',
            '--setenv', 'HOME', '/tmp',
            '--setenv', 'TMPDIR', '/tmp/work',
            '--setenv', 'LANG', 'C.UTF-8',
            '--setenv', 'LC_ALL', 'C.UTF-8',
            '--setenv', 'TERM', 'dumb',
            '--setenv', 'PYTHONNOUSERSITE', '1',
            '--dev', '/dev', '--tmpfs', '/dev/shm', '--proc', '/proc',
            '/usr/bin/python3', '-I', '-B', 'main.py',
        ]

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 1))
            resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_NPROC, (4096, 4096))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

        process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   preexec_fn=limits)
        if stdin_text:
            try:
                process.stdin.write(str(stdin_text).encode('utf-8')[:8192])
            except OSError:
                pass
        try:
            process.stdin.close()
        except OSError:
            pass
        output = bytearray()
        truncated = False
        timed_out = False
        end = time.monotonic() + timeout + 2
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        while selector.get_map():
            if time.monotonic() >= end:
                timed_out = True
                break
            for key, _ in selector.select(timeout=0.2):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    break
                remaining = SANDBOX_MAX_OUTPUT - len(output)
                output.extend(chunk[:max(0, remaining)])
                if len(chunk) > remaining:
                    truncated = True
                    timed_out = True
                    break
            if timed_out:
                break
        if timed_out:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            code_status = process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code_status = process.wait()
        content = output.decode('utf-8', errors='replace').strip() or '(sin salida)'
        if truncated:
            content += '\n… salida truncada.'
        summary = 'tiempo agotado' if timed_out else f'Código de salida: {code_status}'
        return ToolResult('sandbox.run', 'Sandbox',
                          f'Bubblewrap: sin red, HOME oculto, sistema de solo lectura.\n{summary}\n\n{content}',
                          code_status == 0 and not timed_out)
    except OSError as exc:
        return ToolResult('sandbox.run', 'Sandbox', f'No se pudo iniciar el sandbox: {exc}', False)
    finally:
        if selector is not None:
            selector.close()
        if process is not None and process.stdout is not None:
            process.stdout.close()
        shutil.rmtree(work, ignore_errors=True)


MAX_WEB_BYTES = 5 * 1024 * 1024


def _http_get(url, cancelled=None, timeout=20, max_bytes=MAX_WEB_BYTES):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ('http', 'https'):
        raise ValueError('Solo se permiten URL http o https')
    request = urllib.request.Request(url, headers={'User-Agent': 'genesys-da/0.1 (asistente local)'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get_content_type() or 'application/octet-stream'
        charset = response.headers.get_content_charset() or 'utf-8'
        chunks = []
        total = 0
        while True:
            if cancelled and cancelled.is_set():
                raise RuntimeError('Petición cancelada')
            chunk = response.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f'La respuesta supera {max_bytes // (1024 * 1024)} MiB')
            chunks.append(chunk)
    return content_type, charset, b''.join(chunks)


def _html_to_text(value):
    value = re.sub(r'(?is)<(?:script|style)\b.*?</(?:script|style)>', ' ', value)
    value = re.sub(r'(?s)<[^>]+>', ' ', value)
    return re.sub(r'\s+', ' ', html.unescape(value)).strip()


def fetch_url(url, cancelled=None, max_output=32768):
    try:
        content_type, charset, data = _http_get(url, cancelled)
        if 'html' in content_type:
            text_value = _html_to_text(data.decode(charset, errors='replace'))
        elif content_type.startswith('text/') or 'json' in content_type or 'xml' in content_type:
            text_value = data.decode(charset, errors='replace')
        else:
            raise ValueError(f'Tipo de contenido no soportado: {content_type}')
        if len(text_value) > max_output:
            text_value = text_value[:max_output] + '\n… contenido truncado.'
        return ToolResult('web.fetch', 'Página web',
                          f'URL: {url}\nTipo: {content_type}\n\n{text_value}')
    except (OSError, ValueError, RuntimeError) as exc:
        return ToolResult('web.fetch', 'Página web', f'No se pudo obtener {url}: {exc}', False)


def download_url(url, filename='', cancelled=None, max_bytes=64 * 1024 * 1024):
    try:
        content_type, _, data = _http_get(url, cancelled, timeout=30, max_bytes=max_bytes)
    except (OSError, ValueError, RuntimeError) as exc:
        return ToolResult('web.download', 'Descarga', f'No se pudo descargar {url}: {exc}', False)
    name = Path(filename).name if filename else Path(urllib.parse.urlsplit(url).path).name
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name)[:120]
    if not name or name in ('.', '..'):
        name = 'descarga.bin'
    directory = Path.home() / 'Downloads'
    try:
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / name
        stem, suffix = destination.stem, destination.suffix
        counter = 1
        while destination.exists():
            destination = directory / f'{stem}-{counter}{suffix}'
            counter += 1
        fd, temp = tempfile.mkstemp(prefix='.download-', dir=directory)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp, 0o644)
            os.replace(temp, destination)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    except OSError as exc:
        return ToolResult('web.download', 'Descarga', f'No se pudo guardar: {exc}', False)
    return ToolResult('web.download', 'Descarga',
                      f'Archivo: {destination}\nBytes: {len(data)}\nTipo: {content_type}\nFuente: {url}')


SCRIPT_EXTENSIONS = {
    'python': 'py', 'py': 'py', 'python3': 'py',
    'bash': 'sh', 'sh': 'sh', 'shell': 'sh', 'zsh': 'sh',
    'javascript': 'js', 'js': 'js', 'node': 'js',
    'typescript': 'ts', 'ts': 'ts',
    'rust': 'rs', 'rs': 'rs',
    'c': 'c', 'cpp': 'cpp', 'c++': 'cpp', 'cxx': 'cpp', 'h': 'h',
    'java': 'java', 'go': 'go', 'golang': 'go',
    'php': 'php', 'ruby': 'rb', 'rb': 'rb', 'lua': 'lua',
    'sql': 'sql', 'html': 'html', 'css': 'css', 'json': 'json',
    'yaml': 'yml', 'yml': 'yml', 'toml': 'toml', 'perl': 'pl',
    'kotlin': 'kt', 'swift': 'swift', 'scala': 'scala', 'dart': 'dart',
    'elixir': 'ex', 'ex': 'ex', 'haskell': 'hs', 'lisp': 'lisp',
    'scheme': 'scm', 'clojure': 'clj',
}
SCRIPT_MAX_BYTES = 512 * 1024


def script_extension(language='', content=''):
    value = _fold(str(language or '')).strip().lstrip('.')
    if value in SCRIPT_EXTENSIONS:
        return SCRIPT_EXTENSIONS[value]
    text = str(content or '')
    first = text.splitlines()[0].lower() if text.splitlines() else ''
    if first.startswith('#!'):
        if 'python' in first:
            return 'py'
        if 'bash' in first or first.endswith('/sh'):
            return 'sh'
        if 'node' in first:
            return 'js'
    if re.search(r'^\s*(?:def|import|from)\s+\w+', text, re.M):
        return 'py'
    if re.search(r'^\s*(?:function|const|let|var)\s+\w+', text, re.M):
        return 'js'
    if re.search(r'\b(?:fn|use|impl)\s+\w+', text):
        return 'rs'
    return 'txt'


def script_filename(language='', content=''):
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    return f'genesys-da-script-{stamp}.{script_extension(language, content)}'


def save_script(path, content, language=''):
    if not isinstance(content, str) or not content.strip():
        return ToolResult('script.save', 'Script guardado', 'El script está vacío.', False)
    data = content.encode('utf-8')
    if len(data) > SCRIPT_MAX_BYTES:
        return ToolResult('script.save', 'Script guardado',
                          f'El script supera {SCRIPT_MAX_BYTES // 1024} KiB.', False)
    try:
        target = Path(path).expanduser()
        if target.exists() and target.is_dir():
            raise ValueError('La ruta es una carpeta')
        _atomic_write_text(target, content)
        os.chmod(target, 0o644)
    except (OSError, ValueError) as exc:
        return ToolResult('script.save', 'Script guardado', str(exc), False)
    return ToolResult('script.save', 'Script guardado',
                      f'Archivo: {target}\nBytes: {len(data)}\n'
                      f'Lenguaje: {language or script_extension(language, content)}')


def save_script_download(content, filename='', language='', cancelled=None,
                         directory=None):
    if cancelled and cancelled.is_set():
        return ToolResult('script.save', 'Script guardado', 'Descarga cancelada.', False)
    if not isinstance(content, str) or not content.strip():
        return ToolResult('script.save', 'Script guardado', 'El script está vacío.', False)
    directory = Path(directory or Path.home() / 'Downloads')
    extension = script_extension(language, content)
    name = Path(filename).name if filename else script_filename(language, content)
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._')[:120]
    if not name:
        name = script_filename(language, content)
    if not Path(name).suffix:
        name = f'{name}.{extension}'
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / name
        stem, suffix = target.stem, target.suffix
        counter = 1
        while target.exists():
            target = directory / f'{stem}-{counter}{suffix}'
            counter += 1
    except OSError as exc:
        return ToolResult('script.save', 'Script guardado', f'No se pudo preparar: {exc}', False)
    return save_script(target, content, language)


def search_web(query, cancelled=None, max_results=5):
    try:
        url = 'https://html.duckduckgo.com/html/?' + urllib.parse.urlencode({'q': query})
        _, charset, data = _http_get(url, cancelled)
        page = data.decode(charset, errors='replace')
        links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
        snippets = re.findall(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
        results = []
        for index, (href, title) in enumerate(links[:max_results]):
            href = html.unescape(href)
            if href.startswith('//'):
                href = 'https:' + href
            if 'uddg=' in href:
                query_string = urllib.parse.urlsplit(href).query
                href = urllib.parse.parse_qs(query_string).get('uddg', [href])[0]
            clean_title = _html_to_text(title)
            snippet = _html_to_text(snippets[index]) if index < len(snippets) else ''
            results.append(f'{index + 1}. {clean_title}\n   {href}\n   {snippet[:300]}')
        if not results:
            return ToolResult('web.search', 'Búsqueda web',
                              'No encuentro resultados; el buscador puede estar bloqueando la consulta.', False)
        return ToolResult('web.search', 'Búsqueda web',
                          f'Consulta: {query}\n\n' + '\n'.join(results))
    except (OSError, ValueError, RuntimeError) as exc:
        return ToolResult('web.search', 'Búsqueda web', f'No se pudo buscar: {exc}', False)


def _todo_path(state_dir=None):
    return Path(state_dir or Path.home() / '.local/share/genesys-da/chat') / 'todos.json'


def todo_read(state_dir=None):
    path = _todo_path(state_dir)
    if not path.exists():
        return ToolResult('todo.read', 'Tareas', '(sin tareas)')
    try:
        items = json.loads(path.read_text(encoding='utf-8')).get('items', [])
    except (OSError, ValueError) as exc:
        return ToolResult('todo.read', 'Tareas', f'No se pudo leer la lista: {exc}', False)
    if not items:
        return ToolResult('todo.read', 'Tareas', '(sin tareas)')
    return ToolResult('todo.read', 'Tareas',
                      '\n'.join(f'{index + 1}. {item}' for index, item in enumerate(items)))


def todo_write(state_dir, items):
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        return ToolResult('todo.write', 'Tareas', 'La lista debe ser una lista de textos', False)
    cleaned = [item.strip() for item in items if item.strip()][:100]
    path = _todo_path(state_dir)
    try:
        _atomic_write_text(path, json.dumps({'items': cleaned}, ensure_ascii=False, indent=2))
    except OSError as exc:
        return ToolResult('todo.write', 'Tareas', f'No se pudo guardar la lista: {exc}', False)
    return ToolResult('todo.write', 'Tareas',
                      f'{len(cleaned)} tareas guardadas.' if cleaned else 'Lista vacía.')


TOOL_SPECS = {
    'host.temperature': {'group': 'host', 'desc': 'Temperatura de los sensores locales',
                         'args': {}, 'confirm': False, 'needs_project': False},
    'host.memory': {'group': 'host', 'desc': 'Memoria RAM total, disponible y en uso',
                    'args': {}, 'confirm': False, 'needs_project': False},
    'host.disk': {'group': 'host', 'desc': 'Espacio libre y ocupado del disco',
                  'args': {}, 'confirm': False, 'needs_project': False},
    'host.cpu': {'group': 'host', 'desc': 'Modelo, uso y carga del procesador',
                 'args': {}, 'confirm': False, 'needs_project': False},
    'host.network': {'group': 'host', 'desc': 'IPv4 local, interfaz y puerta de enlace',
                     'args': {}, 'confirm': False, 'needs_project': False},
    'host.system': {'group': 'host', 'desc': 'Versión de Ubuntu, núcleo y arquitectura',
                    'args': {}, 'confirm': False, 'needs_project': False},
    'host.datetime': {'group': 'host', 'desc': 'Fecha, hora y zona horaria local',
                      'args': {}, 'confirm': False, 'needs_project': False},
    'fs.read': {'group': 'fs', 'desc': 'Lee un archivo de texto del proyecto',
                'args': {'path': 'ruta relativa'}, 'confirm': False, 'needs_project': True},
    'fs.list': {'group': 'fs', 'desc': 'Lista el contenido de una carpeta',
                'args': {'path': 'ruta opcional'}, 'confirm': False, 'needs_project': True},
    'fs.glob': {'group': 'fs', 'desc': 'Busca archivos por patrón glob',
                'args': {'pattern': 'por ejemplo src/**/*.py'}, 'confirm': False, 'needs_project': True},
    'fs.grep': {'group': 'fs', 'desc': 'Busca texto o regex dentro de archivos',
                'args': {'pattern': 'regex', 'path': 'ruta opcional'}, 'confirm': False, 'needs_project': True},
    'fs.analyze': {'group': 'fs', 'desc': 'Resume una carpeta: archivos, subcarpetas, tamaño y extensiones',
                   'args': {'path': 'ruta opcional'}, 'confirm': False, 'needs_project': True},
    'fs.count': {'group': 'fs', 'desc': 'Cuenta archivos y subcarpetas de una carpeta',
                 'args': {'path': 'ruta opcional'}, 'confirm': False, 'needs_project': True},
    'fs.write': {'group': 'fs', 'desc': 'Crea o sobrescribe un archivo',
                 'args': {'path': 'ruta', 'content': 'texto completo'}, 'confirm': 'write', 'needs_project': True},
    'fs.edit': {'group': 'fs', 'desc': 'Reemplaza un texto exacto en un archivo',
                'args': {'path': 'ruta', 'old': 'texto exacto', 'new': 'nuevo texto'},
                'confirm': 'edit', 'needs_project': True},
    'fs.delete': {'group': 'fs', 'desc': 'Elimina un archivo',
                  'args': {'path': 'ruta'}, 'confirm': 'delete', 'needs_project': True},
    'fs.open': {'group': 'fs', 'desc': 'Abre un archivo con la aplicación predeterminada',
                'args': {'path': 'ruta'}, 'confirm': 'open', 'needs_project': True},
    'shell.run': {'group': 'shell', 'desc': 'Ejecuta un comando sin shell libre',
                  'args': {'command': 'comando'}, 'confirm': 'shell', 'needs_project': True},
    'sandbox.run': {'group': 'sandbox', 'desc': 'Ejecuta código Python en un sandbox sin red ni HOME',
                    'args': {'code': 'código Python', 'stdin': 'entrada opcional'},
                    'confirm': 'sandbox', 'needs_project': False},
    'web.fetch': {'group': 'web', 'desc': 'Descarga una URL http(s)',
                  'args': {'url': 'URL'}, 'confirm': 'web', 'needs_project': False},
    'web.search': {'group': 'web', 'desc': 'Busca en la web',
                   'args': {'query': 'consulta'}, 'confirm': 'web', 'needs_project': False},
    'web.download': {'group': 'web', 'desc': 'Descarga un archivo a ~/Downloads',
                     'args': {'url': 'URL', 'filename': 'nombre opcional'},
                     'confirm': 'download', 'needs_project': False},
    'todo.read': {'group': 'todo', 'desc': 'Lee la lista de tareas',
                  'args': {}, 'confirm': False, 'needs_project': False},
    'todo.write': {'group': 'todo', 'desc': 'Reemplaza la lista de tareas',
                   'args': {'items': 'lista de textos'}, 'confirm': False, 'needs_project': False},
    'project.select': {'group': 'project', 'desc': 'Pide al usuario seleccionar la carpeta del proyecto',
                       'args': {}, 'confirm': False, 'needs_project': False},
    'project.tests': {'group': 'project', 'desc': 'Ejecuta las pruebas del proyecto con confirmación',
                      'args': {}, 'confirm': 'tests', 'needs_project': True},
    'git.status': {'group': 'git', 'desc': 'Estado del repositorio Git',
                   'args': {}, 'confirm': False, 'needs_project': True},
    'git.diff': {'group': 'git', 'desc': 'Diff de cambios, con stat y parche',
                 'args': {'path': 'ruta opcional'}, 'confirm': False, 'needs_project': True},
    'git.log': {'group': 'git', 'desc': 'Últimos commits',
                'args': {'limit': 'número opcional'}, 'confirm': False, 'needs_project': True},
    'git.branch': {'group': 'git', 'desc': 'Rama actual y ramas locales',
                   'args': {}, 'confirm': False, 'needs_project': True},
    'git.add': {'group': 'git', 'desc': 'Prepara archivos para el commit',
                'args': {'paths': 'rutas separadas por comas', 'all': 'true para todo'},
                'confirm': 'git', 'needs_project': True},
    'git.commit': {'group': 'git', 'desc': 'Crea un commit con un mensaje',
                   'args': {'message': 'mensaje del commit'}, 'confirm': 'git', 'needs_project': True},
    'git.push': {'group': 'git', 'desc': 'Sube commits al remoto',
                 'args': {'remote': 'remoto opcional', 'branch': 'rama opcional'},
                 'confirm': 'git', 'needs_project': True},
    'git.pull': {'group': 'git', 'desc': 'Actualiza con fast-forward desde el remoto',
                 'args': {}, 'confirm': 'git', 'needs_project': True},
    'script.save': {'group': 'script', 'desc': 'Guarda un script generado en ~/Downloads',
                    'args': {'content': 'código', 'filename': 'nombre opcional',
                             'language': 'lenguaje opcional'},
                    'confirm': 'script', 'needs_project': False},
    'task': {'group': 'task', 'desc': 'Delega una subtarea acotada al mismo agente',
             'args': {'prompt': 'instrucción de la subtarea'}, 'confirm': False,
             'needs_project': False},
}


def tools_for(text):
    value = _fold(text)
    names = ['fs.read', 'fs.list', 'fs.glob', 'fs.grep', 'project.select', 'task']
    if _has(value, ('escribe', 'escribir', 'crea', 'crear', 'edita', 'editar',
                    'modifica', 'modificar')):
        names += ['fs.write', 'fs.edit']
    if _has(value, ('analiza', 'analizar', 'analisis', 'resumen', 'resume',
                    'cuenta', 'contar', 'cuantos')):
        names += ['fs.analyze', 'fs.count']
    if _has(value, ('borra', 'borrar', 'elimina', 'eliminar')):
        names += ['fs.delete']
    if _has(value, ('abre', 'abrir', 'aplicacion', 'aplicación', 'escritorio', 'editor')):
        names += ['fs.open']
    if _has(value, ('comando', 'terminal', 'shell', 'ejecuta', 'ejecutar', 'corre',
                    'correr', 'instala', 'instalar', 'git', 'cargo', 'npm', 'pip', 'make')):
        names += ['shell.run']
    if _has(value, ('sandbox', 'probar', 'prueba', 'pruebas', 'codigo', 'script', 'programa')):
        names += ['sandbox.run']
    if _has(value, ('web', 'url', 'http', 'https', 'internet', 'descarga', 'descargar')):
        names += ['web.fetch', 'web.search', 'web.download']
    if _has(value, ('tarea', 'tareas', 'pendiente', 'pendientes')):
        names += ['todo.read', 'todo.write']
    if _has(value, ('git', 'commit', 'repositorio', 'rama', 'push', 'pull', 'diff', 'log')):
        names += ['git.status', 'git.diff', 'git.log', 'git.branch']
        if _has(value, ('prepara', 'preparar', 'añade', 'anade', 'add', 'commit',
                        'push', 'sube', 'subir', 'pull', 'actualiza', 'actualizar')):
            names += ['git.add', 'git.commit', 'git.push', 'git.pull']
    if _has(value, ('script', 'scripts')) and _has(value, ('descarga', 'descargar',
                                                           'guarda', 'guardar',
                                                           'crea', 'crear', 'genera',
                                                           'generar', 'haz', 'hazme')):
        names += ['script.save']

    if _has(value, ('temperatura', 'memoria', 'ram', 'disco', 'cpu', 'procesador',
                    'red', 'ip', 'wifi', 'sistema', 'equipo', 'hardware',
                    'hora', 'fecha', 'reloj')):
        names += ['host.temperature', 'host.memory', 'host.disk', 'host.cpu',
                  'host.network', 'host.system', 'host.datetime']
    if _has(value, ('prueba', 'pruebas', 'test', 'tests')):
        names += ['project.tests']
    return list(dict.fromkeys(names))


def host_tools(text):
    """All host-sensor intents in a message, in a stable order."""
    value = _fold(text)
    found = []
    if _has(value, TEMPERATURE_WORDS):
        if _has(value, DEVICE_WORDS) or not _has(value, WEATHER_WORDS):
            found.append('temperature')
    if _has(value, MEMORY_WORDS) and _has(value, MEMORY_CONTEXT):
        found.append('memory')
    if _has(value, DISK_WORDS) and _has(value, DISK_CONTEXT):
        found.append('disk')
    if _has(value, CPU_WORDS) and _has(value, CPU_CONTEXT):
        found.append('cpu')
    if _has(value, NETWORK_WORDS) or (_has(value, ('mac',))
                                      and _has(value, ('direccion', 'fisica', 'address'))):
        found.append('network')
    if _has(value, ('hora', 'fecha', 'reloj')) and not _has(value, CODE_WORDS):
        found.append('datetime')
    if _has(value, SYSTEM_WORDS) and _has(value, DEVICE_WORDS):
        found.append('system')
    return found


def host_query(text):
    """Multiple host readings can be answered deterministically, without the LLM."""
    found = host_tools(text)
    if len(found) < 2:
        return []
    value = _fold(text)
    other = ('archivo', 'archivos', 'fichero', 'carpeta', 'directorio', 'comando',
             'terminal', 'shell', 'web', 'url', 'http', 'internet', 'todo', 'tarea',
             'tareas', 'prueba', 'pruebas', 'test', 'tests')
    return [] if _has(value, other) else found


_AGENT_VERBS = ('lee', 'leer', 'escribe', 'escribir', 'crea', 'crear', 'edita', 'editar',
                'modifica', 'modificar', 'borra', 'borrar', 'elimina', 'eliminar', 'lista',
                'listar', 'muestra', 'mostrar', 'busca', 'buscar', 'encuentra', 'ejecuta',
                'ejecutar', 'corre', 'correr', 'instala', 'instalar', 'descarga', 'descargar',
                'abre', 'abrir', 'prueba', 'probar')
_AGENT_NOUNS = ('archivo', 'archivos', 'fichero', 'ficheros', 'carpeta', 'carpetas',
                'directorio', 'proyecto', 'proyectos', 'codigo', 'comando', 'terminal',
                'shell', 'web', 'url', 'http', 'internet', 'todo', 'tarea', 'tareas',
                'prueba', 'pruebas', 'test', 'tests', 'sandbox', 'script', 'scripts')


def needs_agent(text):
    value = _fold(text)
    if _has(value, ('agente', 'herramienta', 'herramientas', 'tool', 'tools',
                    'delega', 'delegar', 'subagente', 'subtarea', 'sandbox')):
        return True
    if _has(value, _AGENT_VERBS) and _has(value, _AGENT_NOUNS):
        return True
    if _has(value, ('ejecuta', 'ejecutar', 'corre', 'correr')):
        return True
    if _has(value, ('git', 'cargo', 'npm', 'pip', 'make', 'ls', 'cat', 'grep', 'find')):
        return True
    return False


def needs_tool_first(text):
    value = _fold(text)
    return _has(value, _AGENT_VERBS) and _has(value, _AGENT_NOUNS)


CODE_VERBS = ('escribe', 'escribir', 'crea', 'crear', 'haz', 'hazme', 'genera', 'generar',
              'implementa', 'implementar', 'corrige', 'corregir', 'depura', 'depurar',
              'refactoriza', 'refactorizar', 'completa', 'completar', 'arregla', 'arreglar')
CODE_SOFT_VERBS = ('puedes', 'puede', 'podrias', 'podria', 'hacer', 'haces', 'necesito',
                   'necesitas', 'quiero', 'quieres', 'ayudame', 'ayuda')
CODE_WORDS = ('funcion', 'funciones', 'programa', 'programas', 'script', 'scripts',
              'codigo', 'clase', 'clases', 'algoritmo', 'algoritmos', 'metodo', 'metodos')
LANG_WORDS = ('python', 'javascript', 'typescript', 'rust', 'java', 'c++', 'c#', 'c',
              'go', 'bash', 'sql', 'html', 'css', 'kotlin', 'swift', 'php', 'ruby')


def is_coding_request(text):
    value = _fold(text)
    if _has(value, CODE_VERBS) and (_has(value, CODE_WORDS) or _has(value, LANG_WORDS)):
        return True
    return (_has(value, CODE_SOFT_VERBS) and _has(value, CODE_WORDS)
            and _has(value, LANG_WORDS))


def execute(name, args=None, project=None, cancel=None, state_dir=None):
    """Execute one planner tool call and always return a ToolResult."""
    args = args or {}
    try:
        if name == 'host.temperature':
            return temperatures()
        if name == 'host.memory':
            return memory()
        if name == 'host.disk':
            return disk()
        if name == 'host.cpu':
            return cpu()
        if name == 'host.network':
            return network()
        if name == 'host.system':
            return system()
        if name == 'host.datetime':
            return datetime_info()
        if name == 'fs.read':
            return read_project_file(project, args.get('path', ''))
        if name == 'fs.list':
            return list_project(project, args.get('path', '.'))
        if name == 'fs.glob':
            return glob_project(project, args.get('pattern', ''))
        if name == 'fs.grep':
            return grep_project(project, args.get('pattern', ''), args.get('path', '.'), cancelled=cancel)
        if name == 'fs.analyze':
            return analyze_path(Path(project) / args.get('path', '.'), allowed_root=project,
                                mode='analyze')
        if name == 'fs.count':
            return analyze_path(Path(project) / args.get('path', '.'), allowed_root=project,
                                mode='count')
        if name == 'fs.write':
            return write_project_file(project, args.get('path', ''), args.get('content', ''))
        if name == 'fs.edit':
            return edit_project_file(project, args.get('path', ''), args.get('old', ''), args.get('new', ''))
        if name == 'fs.delete':
            return delete_project_file(project, args.get('path', ''))
        if name == 'fs.open':
            return open_project_path(project, args.get('path', ''))
        if name == 'shell.run':
            return run_command(project, args.get('command', ''), cancel)
        if name == 'sandbox.run':
            return sandbox_run(args.get('code', ''), args.get('stdin', ''))
        if name == 'web.fetch':
            return fetch_url(args.get('url', ''), cancel)
        if name == 'web.search':
            return search_web(args.get('query', ''), cancel)
        if name == 'web.download':
            return download_url(args.get('url', ''), args.get('filename', ''), cancel)
        if name == 'git.status':
            return git_status(project, cancel)
        if name == 'git.diff':
            return git_diff(project, args.get('path', ''), cancel)
        if name == 'git.log':
            return git_log(project, args.get('limit', 10), cancel)
        if name == 'git.branch':
            return git_branch(project, cancel)
        if name == 'git.add':
            return git_add(project, args.get('paths', ''), args.get('all', False), cancel)
        if name == 'git.commit':
            return git_commit(project, args.get('message', ''), cancel)
        if name == 'git.push':
            return git_push(project, args.get('remote', ''), args.get('branch', ''), cancel)
        if name == 'git.pull':
            return git_pull(project, cancel)
        if name == 'script.save':
            return save_script_download(args.get('content', ''),
                                        args.get('filename', ''),
                                        args.get('language', ''), cancel)
        if name == 'todo.read':
            return todo_read(state_dir)
        if name == 'todo.write':
            return todo_write(state_dir, args.get('items', []))
        if name == 'project.tests':
            argv = project_test_command(project)
            return run_project_tests(argv, project, cancel or threading.Event())
        return ToolResult(str(name), 'Herramienta', 'Esa herramienta no está disponible.', False)
    except Exception as exc:
        return ToolResult(str(name), 'Herramienta', f'No se pudo completar: {exc}', False)


def run(name):
    function = TOOLS.get(name)
    if function is None:
        return ToolResult(str(name), 'Herramienta', 'Esa herramienta no está disponible.', False)
    try:
        return function()
    except Exception as exc:
        return ToolResult(name, 'Herramienta', f'No se pudo completar la consulta: {exc}', False)
