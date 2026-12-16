__device__ double3 add3(double3 a,double3 b){return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ double3 sub3(double3 a,double3 b){return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ double3 mul3(double3 a,double s){return make_double3(a.x*s,a.y*s,a.z*s);}
__device__ double dot3(double3 a,double3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double3 cross3(double3 a,double3 b){return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ double3 load3(const double* a){return make_double3(a[0],a[1],a[2]);}
__device__ double3 segment_cp(double3 p,double3 a,double3 b){double3 d=sub3(b,a);double dd=dot3(d,d);double t=dd>0?dot3(sub3(p,a),d)/dd:0;t=fmin(1.,fmax(0.,t));return add3(a,mul3(d,t));}
__device__ double dist2(double3 a,double3 b){double3 d=sub3(a,b);return dot3(d,d);}
// Ericson region tests, with a segment fallback for zero/nearly-zero area.
__device__ double3 triangle_cp(double3 p,double3 a,double3 b,double3 c){
 double3 ab=sub3(b,a),ac=sub3(c,a),bc=sub3(c,b);double3 nn=cross3(ab,ac);double m=fmax(dot3(ab,ab),fmax(dot3(ac,ac),dot3(bc,bc)));
 if(dot3(nn,nn)<=1e-28*m*m){double3 x=segment_cp(p,a,b),y=segment_cp(p,b,c),z=segment_cp(p,c,a);double xx=dist2(p,x),yy=dist2(p,y),zz=dist2(p,z);return xx<=yy&&xx<=zz?x:yy<=zz?y:z;}
 double3 ap=sub3(p,a);double d1=dot3(ab,ap),d2=dot3(ac,ap);if(d1<=0&&d2<=0)return a;
 double3 bp=sub3(p,b);double d3=dot3(ab,bp),d4=dot3(ac,bp);if(d3>=0&&d4<=d3)return b;
 double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return add3(a,mul3(ab,d1/(d1-d3)));
 double3 cp=sub3(p,c);double d5=dot3(ab,cp),d6=dot3(ac,cp);if(d6>=0&&d5<=d6)return c;
 double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return add3(a,mul3(ac,d2/(d2-d6)));
 double va=d3*d6-d5*d4;if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0)return add3(b,mul3(bc,(d4-d3)/((d4-d3)+(d5-d6))));
 double den=va+vb+vc;return add3(a,add3(mul3(ab,vb/den),mul3(ac,vc/den)));
}
__device__ double box_dist2(double3 p,const double* lo,const double* hi){double d=0,v[3]={p.x,p.y,p.z};for(int k=0;k<3;k++){double x=fmax(fmax(lo[k]-v[k],0.),v[k]-hi[k]);d+=x*x;}return d;}
struct NearestResult {double best;int face,original;double3 closest;bool bad;};
__device__ NearestResult nearest_result(
 double3 p,const double* tris,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count){
 double best=1.7976931348623157e308;int face=-1,origbest=2147483647;double3 closest=make_double3(0,0,0);int stack[64],top=0;stack[top++]=0;bool bad=false;
 while(top){int n=stack[--top];if(box_dist2(p,lows+3*n,highs+3*n)>best)continue;
  if(count[n]>0){for(int t=start[n];t<start[n]+count[n];t++){const double* x=tris+9*t;double3 q=triangle_cp(p,load3(x),load3(x+3),load3(x+6));double dd=dist2(p,q);int oid=original[t];if(dd<best||(dd==best&&oid<origbest)){best=dd;face=t;origbest=oid;closest=q;}}}
  else {int a=left[n],b=right[n];double da=box_dist2(p,lows+3*a,highs+3*a),db=box_dist2(p,lows+3*b,highs+3*b);if(top>60){bad=true;break;}if(da<db){if(db<=best)stack[top++]=b;if(da<=best)stack[top++]=a;}else{if(da<=best)stack[top++]=a;if(db<=best)stack[top++]=b;}}
 }
 return {best,face,origbest,closest,bad};
}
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
