#!/usr/bin/env python3
import bpy
import csv
import sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view


def args_after_separator():
    import argparse
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--output', required=True)
    return p.parse_args(argv)


def in_camera(scene, camera, obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    coords = [world_to_camera_view(scene, camera, p) for p in corners]
    if not any(p.z > 0 for p in coords):
        return False
    if all(p.x < 0 for p in coords) or all(p.x > 1 for p in coords):
        return False
    if all(p.y < 0 for p in coords) or all(p.y > 1 for p in coords):
        return False
    if all(p.z < 0 for p in coords) or all(p.z > 1 for p in coords):
        return False
    return True


def main():
    args = args_after_separator()
    scene = bpy.context.scene
    if args.end < args.start:
        raise ValueError('El frame final debe ser >= al inicial')
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'visible_objects', 'polygons', 'lights', 'camera_distance'])
        for frame in range(args.start, args.end + 1):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            camera = scene.camera
            if camera is None:
                raise RuntimeError('La escena no tiene cámara activa')
            count = 0
            polygons = 0
            lights = 0
            distances = []
            print(f"[DEBUG] Frame {frame}")
            print(f"[DEBUG] Objects en scene: {len(scene.objects)}")
            for o in scene.objects:
            	print(f"[DEBUG] {o.name}: tipo={o.type}, hide_render={o.hide_render}")
            for inst in depsgraph.object_instances:
                obj = inst.object
                original = obj.original
                if original.hide_render:
                    continue
                if obj.type == 'LIGHT':
                    lights += 1
                    continue
                if obj.type != 'MESH':
                    continue
                matrix = inst.matrix_world.copy()
                corners = [matrix @ Vector(c) for c in obj.bound_box]
                coords = [world_to_camera_view(scene, camera, p) for p in corners]
                if not any(p.z > 0 for p in coords):
                    continue
                if (all(p.x < 0 for p in coords) or all(p.x > 1 for p in coords)
                        or all(p.y < 0 for p in coords) or all(p.y > 1 for p in coords)):
                    continue
                print(f"[DEBUG] Malla aceptada:{obj.name}")
                count += 1
                mesh = obj.to_mesh()
                try:
                    if mesh:
                        polygons += len(mesh.polygons)
                finally:
                    if mesh:
                        obj.to_mesh_clear()
                center = matrix.translation
                distances.append((camera.matrix_world.translation - center).length)
            distance = sum(distances) / len(distances) if distances else 0.0
            writer.writerow([frame, count, polygons, lights, f'{distance:.6f}'])
            print(f'[FEATURES] frame {frame}: objetos={count}, poligonos={polygons}, luces={lights}', flush=True)
    print(f'[FEATURES] CSV generado: {path}', flush=True)


if __name__ == '__main__':
    main()
