"""Reuse exact libigl projection rows only on the sampled mesh snapshot."""
import igl
import numpy as np


class PlaneProjection:
    def __init__(self, mesh):
        self.mesh = mesh
        self.rows = {}

    def remember(self, points, faces, feet):
        for i, p in enumerate(points):
            self.rows[p.tobytes()] = (faces[i], feet[i])

    def lookup(self, mesh, points):
        points = np.ascontiguousarray(points)
        if mesh is self.mesh and len(points):
            try:
                results = [self.rows[p.tobytes()] for p in points]
            except KeyError:
                pass
            else:
                faces, feet = zip(*results)
                return np.asarray(faces), np.asarray(feet)
        return igl.point_mesh_squared_distance(points, mesh.vertices, mesh.faces)[1:]


def project(last, points):
    mesh = last['mesh']
    cache = last.get('projection')
    if cache is None:
        cache = PlaneProjection(mesh)
    return cache.lookup(mesh, points)
