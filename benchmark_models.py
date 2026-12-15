#!/usr/bin/env python3
"""Compare local GGUFs through Genesys Desktop Agent's JSON protocol, in isolated directories."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone


SYSTEM = 'Eres una asistente local. Responde en español de forma clara y concisa.'
DEFAULT_PROMPT = 'Explica brevemente por qué el cielo parece azul.'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def hardware():
    info = {'platform': platform.platform(), 'machine': platform.machine()}
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                info['cpu'] = line.split(':', 1)[1].strip()
                break
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal:'):
                info['memory_total_kib'] = int(line.split()[1])
                break
    except OSError:
        pass
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5,
            check=True)
        info['nvidia_smi'] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info['nvidia_smi'] = None
    return info


def summarize(events, returncode, warmup, runs, layers):
    ready = next((event for event in events if event.get('type') == 'ready'), None)
    answers = [event for event in events if event.get('type') == 'plan']
    errors = [event.get('text', '') for event in events if event.get('type') == 'error']
    if returncode != 0:
        errors.append(f'El proceso terminó con código {returncode}')
    if ready is None:
        errors.append('El motor no emitió ready')
    elif layers > 0 and not ready.get('gpu_offload_supported'):
        errors.append('El backend no declara soporte de GPU; no se acepta como prueba GPU')
    if len(answers) != warmup + runs:
        errors.append(f'Se esperaban {warmup + runs} respuestas y se recibieron {len(answers)}')
    samples = [{'response': item.get('text', ''), 'usage': item.get('usage', {})}
               for item in answers[warmup:]]
    if any(not item['response'].strip() or not item['usage'] for item in samples):
        errors.append('Hay respuestas vacías o sin métricas')
    rates = [item['usage'].get('tokens_per_second', 0) for item in samples]
    return {'status': 'failed' if errors else 'ok', 'errors': errors, 'ready': ready,
            'samples': samples, 'median_tokens_per_second': statistics.median(rates) if rates else None}


def run_model(model, args):
    with tempfile.TemporaryDirectory(prefix='genesys-da-benchmark-') as tmp:
        temp = Path(tmp)
        config = {
            'version': 1, 'data_dir': str(temp / 'memory'), 'developer_mode': True,
            'developer_prompt': SYSTEM,
            'model': {'path': str(model.resolve()), 'name': model.name, 'n_ctx': args.context,
                      'n_gpu_layers': args.gpu_layers, 'chat_template': 'auto',
                      'kv_type_k': args.kv_k, 'kv_type_v': args.kv_v,
                      'download_url': None, 'sha256': None},
            'generation': {'top_k': 40, 'top_p': 0.95, 'temp': 0.0, 'max_tokens': args.max_tokens},
            'api': {'enabled': False, 'host': '127.0.0.1', 'port': 8080, 'token': None},
            'languages': {'installed': []},
        }
        (temp / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        requests = [{'action': 'plan', 'id': str(i), 'system': SYSTEM, 'text': args.prompt,
                     'max_tokens': args.max_tokens, 'temperature': 0.0}
                    for i in range(args.warmup + args.runs)]
        requests.append({'action': 'quit'})
        payload = ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in requests)
        env = os.environ.copy()
        for name in ('MODEL_PATH', 'MODEL_NAME', 'MODEL_CTX', 'MODEL_URL'):
            env.pop(name, None)
        env.update(GENESYS_HOME=tmp, GENESYS_N_GPU_LAYERS=str(args.gpu_layers),
                   ATEN_THREADS=str(args.threads), ATEN_N_BATCH=str(args.batch))
        start = time.monotonic()
        try:
            process = subprocess.run([str(args.backend.resolve())], input=payload, text=True,
                                     capture_output=True, env=env, timeout=args.timeout)
            elapsed = round(time.monotonic() - start, 3)
            events = []
            for line in process.stdout.splitlines():
                try:
                    event = json.loads(line)
                    if isinstance(event, dict):
                        events.append(event)
                except ValueError:
                    continue
            result = summarize(events, process.returncode, args.warmup, args.runs, args.gpu_layers)
            result['stderr_tail'] = process.stderr[-4000:]
            result['process_wall_seconds'] = elapsed
        except subprocess.TimeoutExpired:
            result = {'status': 'failed', 'errors': [f'Tiempo agotado ({args.timeout} s)'],
                      'samples': [], 'process_wall_seconds': round(time.monotonic() - start, 3)}
        result['model'] = model.name
        result['model_bytes'] = model.stat().st_size
        result['model_sha256'] = sha256(model)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, type=Path, help='Binario Genesys Desktop Agent ya compilado')
    parser.add_argument('--model', required=True, type=Path, action='append', help='GGUF local; repetir por modelo')
    parser.add_argument('--output', required=True, type=Path, help='JSON nuevo; no sobrescribe resultados existentes')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--context', type=int, default=1024)
    parser.add_argument('--max-tokens', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch', type=int, default=2048,
                        help='Tamaño máximo del lote de prompt (1–2048; limitado por el contexto)')
    parser.add_argument('--gpu-layers', type=int, default=0, help='0 para CPU; >0 requiere backend CUDA')
    kv_types = ('f16', 'f32', 'bf16', 'q8_0', 'q4_0', 'turbo2', 'turbo3', 'turbo4')
    parser.add_argument('--kv-k', choices=kv_types, default='f16', help='Tipo de caché K')
    parser.add_argument('--kv-v', choices=kv_types, default='f16', help='Tipo de caché V')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=600, help='Segundos por modelo')
    args = parser.parse_args()
    if (args.context <= args.max_tokens or args.max_tokens < 1 or args.threads < 1 or not 1 <= args.batch <= 2048
            or args.gpu_layers < 0 or args.warmup < 0 or args.runs < 1 or args.timeout < 1):
        parser.error('Los parámetros deben ser positivos y el contexto mayor que max-tokens')
    if not args.backend.is_file() or not os.access(args.backend, os.X_OK):
        parser.error('El backend no existe o no es ejecutable')
    if args.output.exists():
        parser.error('El archivo de salida ya existe; elige otro nombre')
    for model in args.model:
        if not model.is_file():
            parser.error(f'No existe el modelo {model}')
    try:
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                             check=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True,
                                    text=True, check=True, timeout=5).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        git, dirty = None, None
    report = {
        'schema_version': 1, 'utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': git, 'git_dirty': dirty, 'hardware': hardware(),
        'backend': args.backend.name, 'backend_sha256': sha256(args.backend),
        'parameters': {'prompt': args.prompt, 'system': SYSTEM, 'context': args.context,
                       'max_tokens': args.max_tokens, 'threads': args.threads,
                       'batch_requested': args.batch,
                       'gpu_layers_requested': args.gpu_layers, 'temperature': 0.0,
                       'kv_type_k': args.kv_k, 'kv_type_v': args.kv_v,
                       'top_k': 40, 'top_p': 0.95, 'warmup': args.warmup, 'runs': args.runs},
        'metric_note': 'tokens_per_second = tokens de salida / tiempo de prompt y generación; no es velocidad de decodificación pura',
        'results': [],
    }
    for model in args.model:
        print(f'Probando {model.name}...', flush=True)
        result = run_model(model, args)
        report['results'].append(result)
        print(f"  {result['status']}: {result.get('median_tokens_per_second')} tok/s", flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'Resultados: {args.output}')
    return 0 if all(item['status'] == 'ok' for item in report['results']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
