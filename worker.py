#!/usr/bin/env python3
import argparse
import json
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post_json(url, data, timeout=20):
    body = json.dumps(data).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manager", required=True)
    parser.add_argument("--blend", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--worker", default=socket.gethostname())
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--log-dir", default="/render/v2/logs")
    args = parser.parse_args()

    blend = Path(args.blend)
    output = Path(args.output)
    log_dir = Path(args.log_dir)

    if not blend.exists():
        raise SystemExit(f"No existe el .blend: {blend}")

    output.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    worker_log = log_dir / f"{args.worker}.log"
    manager = args.manager.rstrip("/")

    print("=== WORKER V2 ===", flush=True)
    print(f"Worker: {args.worker}", flush=True)
    print(f"Manager: {manager}", flush=True)
    print(f"Blend: {blend}", flush=True)
    print(f"Salida: {output}", flush=True)

    while True:
        try:
            reply = post_json(manager + "/get_frame", {"worker": args.worker})
        except Exception as e:
            print(f"[RED] No se pudo contactar al Manager: {e}", flush=True)
            time.sleep(args.poll)
            continue

        status = reply.get("status")

        if status == "done":
            print("No quedan frames. Worker terminado.", flush=True)
            break

        if status == "wait":
            time.sleep(args.poll)
            continue

        if status != "frame":
            print(f"Respuesta inesperada: {reply}", flush=True)
            time.sleep(args.poll)
            continue

        frame = int(reply["frame"])
        predicted = float(reply.get("predicted_seconds", 0.0))
        output_pattern = str(output / "frame_#####")

        cmd = [
            args.blender,
            "-b", str(blend),
            "-o", output_pattern,
            "-f", str(frame),
        ]

        print(
            f"[RENDER] frame {frame} | predicción {predicted:.2f} s",
            flush=True
        )
        start = time.monotonic()

        try:
            with worker_log.open("a", encoding="utf-8") as log:
                log.write(
                    f"\n===== FRAME {frame} | PRED {predicted:.3f}s =====\n"
                )
                log.flush()
                result = subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

            seconds = time.monotonic() - start

            if result.returncode == 0:
                render_status = "ok"
                message = ""
                print(
                    f"[OK] frame {frame} en {seconds:.2f} s "
                    f"(pred {predicted:.2f} s)",
                    flush=True
                )
            else:
                render_status = "error"
                message = f"Blender terminó con código {result.returncode}"
                print(f"[ERROR] frame {frame}: {message}", flush=True)

        except Exception as e:
            seconds = time.monotonic() - start
            render_status = "error"
            message = str(e)
            print(f"[ERROR] frame {frame}: {message}", flush=True)

        while True:
            try:
                post_json(
                    manager + "/report",
                    {
                        "worker": args.worker,
                        "frame": frame,
                        "seconds": seconds,
                        "status": render_status,
                        "message": message,
                    },
                )
                break
            except Exception as e:
                print(
                    f"[RED] No se pudo reportar frame {frame}: {e}. Reintentando...",
                    flush=True,
                )
                time.sleep(args.poll)


if __name__ == "__main__":
    main()
