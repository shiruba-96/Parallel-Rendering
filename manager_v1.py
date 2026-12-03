#!/usr/bin/env python3
import argparse
import csv
import json
import math
import threading
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class RenderState:
    def __init__(self, start, end, results_file, max_retries=2):
        self.pending = deque(range(start, end + 1))
        self.in_progress = {}
        self.completed = set()
        self.failed = set()
        self.attempts = {}
        self.known_workers = set()
        self.worker_count = {}
        self.worker_seconds = {}
        self.max_retries = max_retries
        self.lock = threading.Lock()
        self.results_file = Path(results_file)
        self.results_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.results_file.open('x', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([
                    'timestamp', 'worker', 'frame', 'seconds', 'status', 'message'
                ])
        except FileExistsError:
            raise SystemExit(f'El CSV ya existe: {self.results_file}. Usa un archivo NUEVO por corrida.')

    def get_frame(self, worker):
        with self.lock:
            self.known_workers.add(worker)
            if self.pending:
                frame = self.pending.popleft()
                self.attempts[frame] = self.attempts.get(frame, 0) + 1
                self.in_progress[frame] = worker
                print(f'[ASIGNADO] frame {frame} -> {worker}', flush=True)
                return {'status': 'frame', 'frame': frame}
            if self.in_progress:
                return {'status': 'wait'}
            return {'status': 'done'}

    def report(self, worker, frame, seconds, status, message):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('seconds debe ser finito y no negativo')
        with self.lock:
            if self.in_progress.get(frame) != worker:
                return {'status': 'ignored', 'reason': 'No hay asignación activa coincidente'}
            with self.results_file.open('a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec='seconds'),
                    worker, frame, f'{seconds:.3f}', status, message
                ])
            self.in_progress.pop(frame)
            if status == 'ok':
                self.completed.add(frame)
                self.worker_count[worker] = self.worker_count.get(worker, 0) + 1
                self.worker_seconds[worker] = self.worker_seconds.get(worker, 0.0) + seconds
            elif self.attempts[frame] <= self.max_retries:
                self.pending.append(frame)
                print(f'[REINTENTO] frame {frame}; intento próximo {self.attempts[frame] + 1}', flush=True)
            else:
                self.failed.add(frame)
                print(f'[FALLO DEFINITIVO] frame {frame}', flush=True)
            print(f'[RESULTADO] {worker} | frame {frame} | {status} | {seconds:.2f} s', flush=True)
            return {'status': 'received'}

    def status(self):
        with self.lock:
            return {
                'pending': len(self.pending),
                'in_progress': len(self.in_progress),
                'completed': len(self.completed),
                'failed': len(self.failed),
                'retry_attempts': sum(max(0, n - 1) for n in self.attempts.values()),
                'active_frames': {str(f): w for f, w in self.in_progress.items()},
                'workers': {
                    w: {
                        'completed': self.worker_count.get(w, 0),
                        'mean_seconds': round(self.worker_seconds.get(w, 0.0) / max(1, self.worker_count.get(w, 0)), 3),
                        'total_seconds': round(self.worker_seconds.get(w, 0.0), 3),
                    } for w in sorted(self.known_workers)
                },
            }


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code, data):
            body = json.dumps(data).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/status':
                self._send_json(200, state.status())
            else:
                self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode('utf-8')) if raw else {}
                if self.path == '/get_frame':
                    self._send_json(200, state.get_frame(str(data.get('worker', 'unknown'))))
                elif self.path == '/report':
                    self._send_json(200, state.report(
                        str(data.get('worker', 'unknown')), int(data['frame']),
                        float(data['seconds']), str(data['status']), str(data.get('message', ''))
                    ))
                else:
                    self._send_json(404, {'error': 'not found'})
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                self._send_json(400, {'error': str(exc)})
            except OSError as exc:
                self._send_json(500, {'error': str(exc)})

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description='Manager FIFO sin predicciones ni aprendizaje')
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--results', default='/render/v1/results.csv')
    parser.add_argument('--max-retries', type=int, default=2)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error('--end debe ser mayor o igual que --start')
    if args.max_retries < 0:
        parser.error('--max-retries debe ser no negativo')
    state = RenderState(args.start, args.end, args.results, args.max_retries)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print('=== MANAGER FIFO ===', flush=True)
    print(f'Frames: {args.start}..{args.end}', flush=True)
    print(f'Escuchando: {args.host}:{args.port}', flush=True)
    print(f'Resultados: {args.results}', flush=True)
    print('Ctrl+C para detener.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nManager detenido.', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
