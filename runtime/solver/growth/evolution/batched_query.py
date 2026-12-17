"""Bound OptiX and direct triangle tests, never split the BVH survivors."""


def batched_scene(base, limit=32768):
    if limit < 1:
        raise ValueError("positive broad-phase batch size required")

    class BoundedScene(base):
        broad_limit = limit

    return BoundedScene
