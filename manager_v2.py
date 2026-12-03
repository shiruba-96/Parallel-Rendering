#!/usr/bin/env python3
import argparse
import csv
import json
import math
import statistics
import threading
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class RLSModel:
    def __init__(self, n_features, forgetting=0.995, delta=1000.0):
        self.n = n_features
        self.lam = forgetting
        self.theta = [0.0] * n_features
        self.P = [[delta if i == j else 0.0 for j in range(n_features)]
                  for i in range(n_features)]
        self.samples = 0

    def predict(self, x):
        return sum(a * b for a, b in zip(self.theta, x))

    def update(self, x, y):
        # Px
        px = [sum(self.P[i][j] * x[j] for j in range(self.n))
              for i in range(self.n)]
        denom = self.lam + sum(x[i] * px[i] for i in range(self.n))
        if abs(denom) < 1e-12:
            return

        k = [v / denom for v in px]
        error = y - self.predict(x)

        self.theta = [self.theta[i] + k[i] * error for i in range(self.n)]

        # P = (P - k x^T P) / lambda
        xtp = [sum(x[i] * self.P[i][j] for i in range(self.n))
               for j in range(self.n)]
        self.P = [
            [(self.P[i][j] - k[i] * xtp[j]) / self.lam
             for j in range(self.n)]
            for i in range(self.n)
        ]
        self.samples += 1


class RenderState:
    FEATURE_NAMES = [
        "frame_norm",
        "visible_objects_norm",
        "polygons_norm",
        "lights_norm",
        "camera_distance_norm",
    ]

    def __init__(self, start, end, results_file, features_file,
                 warm_start=None, forgetting=0.995, min_samples=10,
                 max_retries=2, prediction_limit=3.0, advantage_weight=0.65):
        self.pending = list(range(start, end + 1))
        self.in_progress = {}
        self.completed = set()
        self.failed = set()
        self.attempts = {}
        self.max_retries = max_retries
        self.prediction_limit = prediction_limit
        self.advantage_weight = advantage_weight
        self.lock = threading.Lock()

        self.results_file = Path(results_file)
        self.results_file.parent.mkdir(parents=True, exist_ok=True)

        self.features = self._load_features(features_file, start, end)
        self.stats = self._compute_stats()
        self.models = {}
        self.worker_mean = {}
        self.worker_count = {}
        self.known_workers = set()
        self.forgetting = forgetting
        self.min_samples = min_samples

        if self.results_file.exists() and self.results_file.stat().st_size > 0:
            raise SystemExit(f"El CSV de salida ya existe: {self.results_file}.")
        if True:
            with self.results_file.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "timestamp", "worker", "frame",
                    "predicted_seconds", "seconds", "absolute_error",
                    "status", "message",
                    "visible_objects", "polygons", "lights", "camera_distance"
                ])

        if warm_start:
            self._warm_start(warm_start)

    def _load_features(self, filename, start, end):
        path = Path(filename)
        if not path.exists():
            raise SystemExit(f"No existe el archivo de características: {path}")

        data = {}
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                frame = int(row["frame"])
                data[frame] = {
                    "frame": frame,
                    "visible_objects": float(row["visible_objects"]),
                    "polygons": float(row["polygons"]),
                    "lights": float(row["lights"]),
                    "camera_distance": float(row["camera_distance"]),
                }

        missing = [f for f in range(start, end + 1) if f not in data]
        if missing:
            preview = ", ".join(map(str, missing[:10]))
            raise SystemExit(
                f"Faltan características para {len(missing)} frames. "
                f"Primeros: {preview}"
            )
        return data

    def _compute_stats(self):
        fields = ["frame", "visible_objects", "polygons", "lights", "camera_distance"]
        stats = {}
        rows = list(self.features.values())
        for name in fields:
            vals = [float(r[name]) for r in rows]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
            std = math.sqrt(var)
            stats[name] = (mean, std if std > 1e-12 else 1.0)
        return stats

    def _x(self, frame):
        r = self.features[frame]

        def z(name):
            mean, std = self.stats[name]
            return (float(r[name]) - mean) / std

        # Intercepto + características normalizadas
        return [
            1.0,
            z("frame"),
            z("visible_objects"),
            z("polygons"),
            z("lights"),
            z("camera_distance"),
        ]

    def _model(self, worker):
        if worker not in self.models:
            self.models[worker] = RLSModel(
                n_features=6,
                forgetting=self.forgetting
            )
        return self.models[worker]

    def _update_worker_mean(self, worker, seconds):
        count = self.worker_count.get(worker, 0)
        old = self.worker_mean.get(worker, 0.0)
        new_count = count + 1
        self.worker_mean[worker] = old + (seconds - old) / new_count
        self.worker_count[worker] = new_count

    def _warm_start(self, filename):
        path = Path(filename)
        if not path.exists():
            raise SystemExit(f"No existe warm-start CSV: {path}")

        loaded = 0
        skipped = 0
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    if row.get("status", "ok") != "ok":
                        continue
                    frame = int(row["frame"])
                    if frame not in self.features:
                        skipped += 1
                        continue
                    worker = str(row["worker"])
                    seconds = float(row["seconds"])
                    if seconds <= 0:
                        continue
                    self.known_workers.add(worker)
                    self._model(worker).update(self._x(frame), seconds)
                    self._update_worker_mean(worker, seconds)
                    loaded += 1
                except (KeyError, ValueError):
                    skipped += 1

        print(
            f"[WARM START] {loaded} muestras cargadas; {skipped} omitidas.",
            flush=True
        )

    def _predict(self, worker, frame):
        model = self._model(worker)
        # Baseline robusto hasta reunir suficientes muestras.
        baseline = self.worker_mean.get(worker)
        if baseline is None and self.worker_mean:
            baseline = statistics.median(self.worker_mean.values())
        if baseline is None:
            baseline = 1.0
        baseline = max(0.05, baseline)
        if model.samples < self.min_samples:
            return baseline
        p = model.predict(self._x(frame))
        if not math.isfinite(p) or p <= 0:
            return baseline
        # Una mala estimación inicial no controla por completo el scheduler.
        return min(max(p, baseline / self.prediction_limit),
                   baseline * self.prediction_limit)

    def _choose_frame(self, worker):
        """Priorización mixta: ventaja relativa y trabajos largos (LPT).

        La estimación no es una garantía de menor makespan.
        """
        if not self.pending:
            return None
        peers = [w for w in self.known_workers if w != worker]
        candidates = []
        for frame in self.pending:
            mine = self._predict(worker, frame)
            if peers:
                best_other = min(self._predict(w, frame) for w in peers)
                relative = best_other / max(mine, 0.05)
            else:
                relative = 1.0
            candidates.append((frame, mine, relative))
        durations = [c[1] for c in candidates]
        low, high = min(durations), max(durations)
        spread = max(high - low, 1e-9)
        scored = []
        for frame, duration, relative in candidates:
            # Puntuación acotada para evitar que ratios extremos dominen.
            relative_score = min(1.0, relative / 3.0)
            longest_first = (duration - low) / spread if high > low else 0.0
            score = (self.advantage_weight * relative_score +
                     (1 - self.advantage_weight) * longest_first)
            scored.append((score, duration, -frame, frame))
        return max(scored)[3]

    def get_frame(self, worker):
        with self.lock:
            self.known_workers.add(worker)
            self._model(worker)

            if self.pending:
                frame = self._choose_frame(worker)
                self.pending.remove(frame)
                self.attempts[frame] = self.attempts.get(frame, 0) + 1
                predicted = self._predict(worker, frame)
                self.in_progress[frame] = {
                    "worker": worker,
                    "predicted": predicted,
                }
                print(
                    f"[ASIGNADO] frame {frame} -> {worker} | "
                    f"predicción {predicted:.2f} s",
                    flush=True,
                )
                return {
                    "status": "frame",
                    "frame": frame,
                    "predicted_seconds": round(predicted, 6),
                }

            if self.in_progress:
                return {"status": "wait"}

            return {"status": "done"}

    def report(self, worker, frame, seconds, status, message):
        with self.lock:
            assignment = self.in_progress.get(frame)
            if assignment is None or assignment["worker"] != worker:
                return {"status": "ignored", "reason": "No hay asignación activa coincidente"}
            self.in_progress.pop(frame)
            predicted = float(assignment["predicted"])
            error = abs(seconds - predicted) if status == "ok" else ""

            if status == "ok":
                self.completed.add(frame)
                self._model(worker).update(self._x(frame), seconds)
                self._update_worker_mean(worker, seconds)
            else:
                if self.attempts.get(frame, 0) <= self.max_retries:
                    self.pending.append(frame)
                    print(f"[REINTENTO] frame {frame}; intento próximo {self.attempts[frame] + 1}", flush=True)
                else:
                    self.failed.add(frame)
                    print(f"[FALLO DEFINITIVO] frame {frame}", flush=True)

            feat = self.features[frame]
            with self.results_file.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    worker,
                    frame,
                    f"{predicted:.3f}",
                    f"{seconds:.3f}",
                    f"{error:.3f}" if error != "" else "",
                    status,
                    message,
                    int(feat["visible_objects"]),
                    int(feat["polygons"]),
                    int(feat["lights"]),
                    f"{feat['camera_distance']:.6f}",
                ])

            if status == "ok":
                print(
                    f"[RESULTADO] {worker} | frame {frame} | "
                    f"real {seconds:.2f} s | pred {predicted:.2f} s | "
                    f"error {error:.2f} s | muestras RLS={self._model(worker).samples}",
                    flush=True,
                )
            else:
                print(
                    f"[RESULTADO] {worker} | frame {frame} | {status} | "
                    f"{seconds:.2f} s",
                    flush=True,
                )

            return {"status": "received"}

    def status(self):
        with self.lock:
            return {
                "pending": len(self.pending),
                "in_progress": len(self.in_progress),
                "completed": len(self.completed),
                "failed": len(self.failed),
                "retry_attempts": sum(max(0, n - 1) for n in self.attempts.values()),
                "active_frames": {
                    str(frame): info["worker"]
                    for frame, info in self.in_progress.items()
                },
                "workers": {
                    w: {
                        "rls_samples": self._model(w).samples,
                        "mean_seconds": round(self.worker_mean.get(w, 0.0), 3),
                    }
                    for w in sorted(self.known_workers)
                },
            }


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self):
            if self.path == "/status":
                self._send_json(200, state.status())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            try:
                data = self._read_json()

                if self.path == "/get_frame":
                    worker = str(data.get("worker", "unknown"))
                    self._send_json(200, state.get_frame(worker))
                    return

                if self.path == "/report":
                    worker = str(data.get("worker", "unknown"))
                    frame = int(data["frame"])
                    seconds = float(data["seconds"])
                    status = str(data["status"])
                    message = str(data.get("message", ""))
                    self._send_json(
                        200,
                        state.report(worker, frame, seconds, status, message),
                    )
                    return

                self._send_json(404, {"error": "not found"})
            except Exception as e:
                self._send_json(400, {"error": str(e)})

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--features", default=None, help="CSV existente")
    parser.add_argument("--blend", default=None, help="Archivo .blend para extraer features automaticamente")
    parser.add_argument("--blender", default="blender", help="Ruta al ejecutable Blender")
    parser.add_argument("--extractor", default=str(Path(__file__).with_name("extract_features.py")))
    parser.add_argument("--warm-start", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--results", default="/render/v2/results.csv")
    parser.add_argument("--forgetting", type=float, default=0.995)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--prediction-limit", type=float, default=3.0)
    parser.add_argument("--advantage-weight", type=float, default=0.65)
    args = parser.parse_args()

    if args.end < args.start:
        raise SystemExit("--end debe ser mayor o igual que --start")
    if not (0.0 < args.forgetting <= 1.0):
        raise SystemExit("--forgetting debe estar entre 0 y 1")

    if args.min_samples < 1 or args.max_retries < 0 or args.prediction_limit < 1:
        raise SystemExit("Parámetros de aprendizaje/reintentos no válidos")
    if not 0 <= args.advantage_weight <= 1:
        raise SystemExit("--advantage-weight debe estar entre 0 y 1")

    features_path = args.features or "/render/v2/features.csv"
    extraction_seconds = 0.0
    if args.blend:
        if not Path(args.blend).is_file():
            raise SystemExit(f"No existe la escena: {args.blend}")
        if not Path(args.extractor).is_file():
            raise SystemExit(f"No existe el extractor: {args.extractor}")
        cmd = [args.blender, "-b", args.blend, "-t", "1", "-P", args.extractor,
               "--", "--start", str(args.start), "--end", str(args.end),
               "--output", features_path]
        print("[FEATURES] Extrayendo características antes del render...", flush=True)
        t0 = time.monotonic()
        try:
            subprocess.run(cmd, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Falló la extracción de características: {exc}")
        extraction_seconds = time.monotonic() - t0
        print(f"[FEATURES] Extracción completada en {extraction_seconds:.2f} s", flush=True)
    elif not args.features:
        raise SystemExit("Indica --blend para extracción automática o --features para CSV existente")

    state = RenderState(
        args.start,
        args.end,
        args.results,
        features_path,
        warm_start=args.warm_start,
        forgetting=args.forgetting,
        min_samples=args.min_samples,
        max_retries=args.max_retries,
        prediction_limit=args.prediction_limit,
        advantage_weight=args.advantage_weight,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    print("=== MANAGER V2 MEJORADO (RLS) ===", flush=True)
    print(f"Frames: {args.start}..{args.end}", flush=True)
    print(f"Características: {features_path}", flush=True)
    print(f"Tiempo extracción: {extraction_seconds:.2f} s", flush=True)
    print(f"Warm start: {args.warm_start or 'NO'}", flush=True)
    print(f"Escuchando: {args.host}:{args.port}", flush=True)
    print(f"Resultados: {args.results}", flush=True)
    print("Ctrl+C para detener.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nManager detenido.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
