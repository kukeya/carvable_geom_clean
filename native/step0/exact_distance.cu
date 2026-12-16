#include "collision/gpu_geometry.cu"
// Reuse the frozen double-precision nearest-triangle BVH. Determine the sign
// from the closest feature without inverting a poorly conditioned Gram matrix
// on the very thin triangles created by the exact CGAL guard union.
__device__ double orientation_xy(double3 a, double3 b, double3 p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

__device__ bool horizontal_surface_contains(double3 p, const double3 *v) {
    if (v[0].z != p.z || v[1].z != p.z || v[2].z != p.z) return false;
    double scale = fmax(1.0, fmax(fabs(p.x), fabs(p.y)));
    for (int i = 0; i < 3; ++i) {
        scale = fmax(scale, fmax(fabs(v[i].x), fabs(v[i].y)));
    }
    // Certify all three edge signs with an error allowance in physical mm^2.
    // A point too near an edge remains on the full robust fallback path.
    double error = 128.0 * 2.2204460492503131e-16 * scale * scale;
    double a = orientation_xy(v[0], v[1], p);
    double b = orientation_xy(v[1], v[2], p);
    double c = orientation_xy(v[2], v[0], p);
    return (a > error && b > error && c > error) ||
           (a < -error && b < -error && c < -error);
}

__device__ double d_space_pseudonormal(
    double3 p, NearestResult &hit, const double *triangles,
    const double *face_normals, const double *vertex_normals,
    const double *edge_normals, bool &uncertain
) {
    if (hit.face < 0 || !isfinite(hit.best)) {
        uncertain = true;
        return 0.0;
    }
    if (hit.best == 0.0 && p.x == hit.closest.x &&
        p.y == hit.closest.y && p.z == hit.closest.z) {
        uncertain = false;
        return 0.0;
    }
    int f = hit.face;
    const double *v = triangles + 9 * f;
    double3 verts[3] = {load3(v), load3(v + 3), load3(v + 6)};
    double3 normal = load3(face_normals + 3 * f);
    double sq[3] = {
        dist2(hit.closest, verts[0]),
        dist2(hit.closest, verts[1]),
        dist2(hit.closest, verts[2])
    };
    int vertex = sq[0] <= sq[1] && sq[0] <= sq[2] ? 0 : sq[1] <= sq[2] ? 1 : 2;
    double extent = sqrt(fmax(1.0, dot3(verts[vertex], verts[vertex])));
    double guard = 128.0 * 2.2204460492503131e-16 * extent;
    double guard_sq = guard * guard;
    if (sq[vertex] <= guard_sq) {
        normal = load3(vertex_normals + 9 * f + 3 * vertex);
        for (int i = 0; i < 3; ++i)
            if (i != vertex && sq[i] <= guard_sq && sq[vertex] != 0.0) uncertain = true;
    } else {
        int edge = -1;
        double edge_sq = 1.7976931348623157e308;
        for (int i = 0; i < 3; ++i) {
            double3 projected = segment_cp(hit.closest, verts[(i + 1) % 3], verts[(i + 2) % 3]);
            double distance = dist2(projected, hit.closest);
            if (distance < edge_sq) {
                edge = i;
                edge_sq = distance;
            }
        }
        if (edge_sq <= guard_sq) normal = load3(edge_normals + 9 * f + 3 * edge);
    }
    double squared_norm = dot3(normal, normal);
    double side = dot3(sub3(p, hit.closest), normal);
    double length = sqrt(fmax(0.0, hit.best));
    if (!(squared_norm > 1e-300) ||
        (fabs(side) <= guard * sqrt(squared_norm) * fmax(1.0, length) && length > guard)) {
        uncertain = true;
    }
    if (uncertain && length < 1e-7 && horizontal_surface_contains(p, verts)) {
        // A strict in-plane triangle interior proves exact zero distance,
        // even when the computed closest-point interpolation had roundoff.
        hit.best = 0.0;
        hit.closest = p;
        uncertain = false;
        return 0.0;
    }
    return copysign(length, side);
}

extern "C" __global__ void d_space_nearest_signed(
    const double *points, int n, const double *triangles, const double *fn,
    const double *vn, const double *en, const double *area, const int *original,
    const double *lows, const double *highs, const int *left, const int *right,
    const int *start, const int *count, double *out_d2, double *out_sd,
    int *out_face, double *out_cp, unsigned char *out_bad
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double3 p = load3(points + 3 * i);
    NearestResult r = nearest_result(p, triangles, original, lows, highs, left, right, start, count);
    bool uncertain = r.bad;
    out_sd[i] = d_space_pseudonormal(p, r, triangles, fn, vn, en, uncertain);
    out_d2[i] = r.best;
    out_face[i] = r.face < 0 ? -1 : r.original;
    out_cp[3 * i] = r.closest.x;
    out_cp[3 * i + 1] = r.closest.y;
    out_cp[3 * i + 2] = r.closest.z;
    out_bad[i] = uncertain;
}

extern "C" __global__ void d_space_nearest_signed_only(
    const double *points, int n, const double *triangles, const double *fn,
    const double *vn, const double *en, const double *area, const int *original,
    const double *lows, const double *highs, const int *left, const int *right,
    const int *start, const int *count, double *out_sd, unsigned char *out_bad
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double3 p = load3(points + 3 * i);
    NearestResult r = nearest_result(p, triangles, original, lows, highs, left, right, start, count);
    bool uncertain = r.bad;
    out_sd[i] = d_space_pseudonormal(p, r, triangles, fn, vn, en, uncertain);
    out_bad[i] = uncertain;
}
