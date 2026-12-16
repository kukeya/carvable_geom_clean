// Disk and raster primitives from the repository local_drop_kernel.cu.
// Millimetres, with output heights measured at the ball centre.
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#define DBL_EPSILON 2.2204460492503131e-16

struct Point {
    double x, y, z;
};

struct Triangle {
    Point a, b, c, ab, ac, n;
};

__device__ Point sub(Point a, Point b) {
    return {a.x-b.x, a.y-b.y, a.z-b.z};
}

__device__ Point mul_add(Point a, Point d, double t) {
    return {fma(t,d.x,a.x), fma(t,d.y,a.y), fma(t,d.z,a.z)};
}

__device__ Point read_point(const double* p, int i) {
    return {p[3*i], p[3*i+1], p[3*i+2]};
}

__device__ Triangle read_triangle(const double* vertices, const int* faces, int i) {
    const Point a = read_point(vertices, faces[3*i]);
    const Point b = read_point(vertices, faces[3*i+1]);
    const Point c = read_point(vertices, faces[3*i+2]);
    const Point ab = sub(b, a);
    const Point ac = sub(c, a);
    const Point n = {
        ab.y*ac.z-ab.z*ac.y, ab.z*ac.x-ab.x*ac.z, ab.x*ac.y-ab.y*ac.x
    };
    return {a, b, c, ab, ac, n};
}

__device__ bool inside_projected(const Triangle& t, double x, double y, double* z) {
    const double dx = x-t.a.x;
    const double dy = y-t.a.y;
    const double b = (dx*t.ac.y-dy*t.ac.x)/t.n.z;
    const double c = (t.ab.x*dy-t.ab.y*dx)/t.n.z;
    const double tolerance = 128.0*DBL_EPSILON;
    if (b < -tolerance || c < -tolerance || (1.0-b-c) < -tolerance) return false;
    *z = fma(c,t.ac.z,fma(b,t.ab.z,t.a.z));
    return true;
}

__device__ double disk_point(Point p, double x, double y, double r2) {
    const double dx = p.x-x;
    const double dy = p.y-y;
    return dx*dx+dy*dy <= r2*(1.0+128.0*DBL_EPSILON) ? p.z : -INFINITY;
}

__device__ double disk_edge(Point a, Point b, double x, double y, double r2) {
    const Point d = sub(b,a);
    const double len2 = d.x*d.x+d.y*d.y;
    if (len2 == 0.0) return -INFINITY;
    const double length = sqrt(len2);
    const double ex = d.x/length;
    const double ey = d.y/length;
    const double ax = a.x-x;
    const double ay = a.y-y;
    const double offset = ax*ey-ay*ex;
    const double section2 = fma(-offset,offset,r2);
    if (section2 < -128.0*DBL_EPSILON*r2) return -INFINITY;
    const double centre = -(ax*ex+ay*ey);
    const double half = sqrt(fmax(0.0,section2));
    const double low = fmax(0.0,(centre-half)/length);
    const double high = fmin(1.0,(centre+half)/length);
    if (low > high+128.0*DBL_EPSILON) return -INFINITY;
    return fma(fmax(0.0,fmin(1.0,d.z >= 0.0 ? high : low)),d.z,a.z);
}

__device__ double disk_triangle(const Triangle& t, double x, double y, double radius) {
    const double r2 = radius*radius;
    double height = fmax(disk_point(t.a,x,y,r2),disk_point(t.b,x,y,r2));
    height = fmax(height,disk_point(t.c,x,y,r2));
    height = fmax(height,disk_edge(t.a,t.b,x,y,r2));
    height = fmax(height,disk_edge(t.b,t.c,x,y,r2));
    height = fmax(height,disk_edge(t.c,t.a,x,y,r2));
    if (t.n.z != 0.0) {
        const double horizontal = hypot(t.n.x,t.n.y);
        const double scale = horizontal == 0.0 ? 0.0 : copysign(radius/horizontal,t.n.z);
        double z;
        if (inside_projected(t,x-scale*t.n.x,y-scale*t.n.y,&z)) height = fmax(height,z);
    }
    return height;
}

__device__ void atomic_max_double(double* address, double value) {
    unsigned long long* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long previous = atomicCAS(bits,0ull,0ull);
    while (value > __longlong_as_double(previous)) {
        const auto observed = atomicCAS(bits,previous,__double_as_longlong(value));
        if (observed == previous) break;
        previous = observed;
    }
}

extern "C" __global__
void project_vertices(const double* world, int count, const double* frame, double* projected) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const Point p = read_point(world,i);
    for (int j=0; j<3; ++j) {
        projected[3*i+j] = p.x*frame[3*j]+p.y*frame[3*j+1]+p.z*frame[3*j+2];
    }
}

extern "C" __global__
void refit_nodes(const double* vertices, const int* faces, const int* nodes,
                 const int* level, int count, double* bounds) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const int index = level[i];
    const int* node = nodes+4*index;
    double* box = bounds+5*index;
    if (node[0] < 0) {
        double lx=INFINITY, ly=INFINITY, hx=-INFINITY, hy=-INFINITY, hz=-INFINITY;
        for (int t=node[2]; t<node[3]; ++t) {
            for (int k=0; k<3; ++k) {
                const Point p = read_point(vertices,faces[3*t+k]);
                lx=fmin(lx,p.x); ly=fmin(ly,p.y);
                hx=fmax(hx,p.x); hy=fmax(hy,p.y); hz=fmax(hz,p.z);
            }
        }
        box[0]=lx; box[1]=ly; box[2]=hx; box[3]=hy; box[4]=hz;
    } else {
        const double* left = bounds+5*node[0];
        const double* right = bounds+5*node[1];
        box[0]=fmin(left[0],right[0]); box[1]=fmin(left[1],right[1]);
        box[2]=fmax(left[2],right[2]); box[3]=fmax(left[3],right[3]);
        box[4]=fmax(left[4],right[4]);
    }
}

// Highest point in triangle intersect square. The maximum of its affine
// height lies at a triangle vertex, a triangle-edge/square-edge crossing,
// or a square corner in the projected triangle. Projected vertical faces
// attain their maximum on their edges.
__device__ double pixel_triangle(const Triangle& t, double x0, double y0,
                                 double x1, double y1) {
    const double scale=fmax(1.0,fmax(fabs(x0),fabs(y0)));
    const double guard=64*DBL_EPSILON*scale;
    x0-=guard; y0-=guard; x1+=guard; y1+=guard;
    Point v[3]={t.a,t.b,t.c};
    double top=-INFINITY;
    for (int i=0; i<3; ++i) {
        const Point a=v[i], b=v[(i+1)%3];
        if (a.x>=x0 && a.x<=x1 && a.y>=y0 && a.y<=y1) top=fmax(top,a.z);
        const Point d=sub(b,a);
        if (d.x!=0.0) {
            const double low=(x0-a.x)/d.x, high=(x1-a.x)/d.x;
            const double left_y=fma(low,d.y,a.y), right_y=fma(high,d.y,a.y);
            if (low>=0.0 && low<=1.0 && left_y>=y0 && left_y<=y1)
                top=fmax(top,fma(low,d.z,a.z));
            if (high>=0.0 && high<=1.0 && right_y>=y0 && right_y<=y1)
                top=fmax(top,fma(high,d.z,a.z));
        }
        if (d.y!=0.0) {
            const double low=(y0-a.y)/d.y, high=(y1-a.y)/d.y;
            const double bottom_x=fma(low,d.x,a.x), top_x=fma(high,d.x,a.x);
            if (low>=0.0 && low<=1.0 && bottom_x>=x0 && bottom_x<=x1)
                top=fmax(top,fma(low,d.z,a.z));
            if (high>=0.0 && high<=1.0 && top_x>=x0 && top_x<=x1)
                top=fmax(top,fma(high,d.z,a.z));
        }
    }
    if (t.n.z!=0.0) {
        double z;
        if (inside_projected(t,x0,y0,&z)) top=fmax(top,z);
        if (inside_projected(t,x0,y1,&z)) top=fmax(top,z);
        if (inside_projected(t,x1,y0,&z)) top=fmax(top,z);
        if (inside_projected(t,x1,y1,&z)) top=fmax(top,z);
    }
    const double top_vertex=fmax(t.a.z,fmax(t.b.z,t.c.z));
    return fmin(top,top_vertex)+1e-10;
}

extern "C" __global__
void raster_max_z(const double* vertices, const int* faces, int count, int width,
                  double x0, double y0, double pitch, double* zbuffer) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Triangle t=read_triangle(vertices,faces,i);
    const double lx=fmin(t.a.x,fmin(t.b.x,t.c.x)), ly=fmin(t.a.y,fmin(t.b.y,t.c.y));
    const double hx=fmax(t.a.x,fmax(t.b.x,t.c.x)), hy=fmax(t.a.y,fmax(t.b.y,t.c.y));
    const double hz=fmax(t.a.z,fmax(t.b.z,t.c.z))+1e-10;
    const int xlow=max(0,int(floor((lx-x0)/pitch-1e-10)));
    const int ylow=max(0,int(floor((ly-y0)/pitch-1e-10)));
    const int xhigh=min(width-1,int(floor((hx-x0)/pitch+1e-10)));
    const int yhigh=min(width-1,int(floor((hy-y0)/pitch+1e-10)));
    for (int iy=ylow; iy<=yhigh; ++iy) {
        for (int ix=xlow; ix<=xhigh; ++ix) {
            double* const cell=zbuffer+iy*width+ix;
            if (__longlong_as_double(atomicCAS(reinterpret_cast<unsigned long long*>(cell),
                                                 0ull,0ull))>=hz) continue;
            const double left=x0+ix*pitch, bottom=y0+iy*pitch;
            const double top=pixel_triangle(t,left,bottom,left+pitch,bottom+pitch);
            if (top>-INFINITY) atomic_max_double(cell,top);
        }
    }
}

extern "C" __global__
void pyramid_reduce(double* tree, int parent_offset, int child_offset, int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=width*width) return;
    const int index=child_offset+2*(i%width)+4*width*(i/width);
    tree[parent_offset+i]=fmax(fmax(tree[index],tree[index+1]),
                             fmax(tree[index+2*width],tree[index+2*width+1]));
}

__device__ double exact_disk_bvh(const double* vertices, const int* faces, const int* nodes,
                                 const double* bounds, double x, double y, double radius,
                                 double best) {
    constexpr double xy_guard=1e-10;
    const double reach2=(radius+xy_guard)*(radius+xy_guard);
    const double inner2=(radius-xy_guard)*(radius-xy_guard);
    int stack[48];
    int size=1;
    stack[0]=0;
    while (size) {
        const int index=stack[--size];
        const int* node=nodes+4*index;
        const double* box=bounds+5*index;
        const double hz=box[4];
        if (hz<=best) continue;
        const double dx=fmax(0.0,fmax(box[0]-x,x-box[2]));
        const double dy=fmax(0.0,fmax(box[1]-y,y-box[3]));
        if (dx*dx+dy*dy>reach2) continue;
        const double fx=fmax(fabs(box[0]-x),fabs(box[2]-x));
        const double fy=fmax(fabs(box[1]-y),fabs(box[3]-y));
        if (fx*fx+fy*fy<=inner2) {
            best=fmax(best,hz);
            continue;
        }
        if (node[0]<0) {
            for (int j=node[2]; j<node[3]; ++j) {
                const Triangle tri=read_triangle(vertices,faces,j);
                if (fmax(tri.a.z,fmax(tri.b.z,tri.c.z))>best)
                    best=fmax(best,disk_triangle(tri,x,y,radius));
            }
        } else {
            int first=node[0], second=node[1];
            if (bounds[5*first+4]<bounds[5*second+4]) {
                first=node[1]; second=node[0];
            }
            stack[size++]=second;
            stack[size++]=first;
        }
    }
    return best;
}

__device__ double raster_disk_upper(const double* tree, int n, int levels, double x0,
                                     double y0, double pitch, double x, double y,
                                     double radius, double tolerance,
                                     double* enclosed) {
    const double half_diag=0.7071067811865475244*pitch;
    const double upper_reach=radius+half_diag+1e-10;
    const double lower_reach=fmax(0.0,radius-half_diag-1e-10);
    const double upper_reach2=upper_reach*upper_reach;
    const double lower_reach2=lower_reach*lower_reach;
    double lower=-INFINITY, upper=-INFINITY;
    // 8k base grid fits in the two 14-bit coordinates. Its complete
    // quadtree has at most 3*13+1 pending nodes under depth-first descent.
    unsigned stack[48];
    int size=1;
    stack[0]=0u;
    while (size) {
        const unsigned code=stack[--size];
        const int depth=code>>28, py=(code>>14)&16383, px=code&16383;
        const int width=1<<depth, stride=n>>depth;
        const int offset=(width*width-1)/3;
        const double zmax=tree[offset+py*width+px];
        // Descendants can improve neither the upper nor the lower bound.
        if (zmax<=lower) continue;
        const double lx=x0+(px*stride+0.5)*pitch, ly=y0+(py*stride+0.5)*pitch;
        const double hx=lx+(stride-1)*pitch, hy=ly+(stride-1)*pitch;
        const double dx=fmax(0.0,fmax(lx-x,x-hx)), dy=fmax(0.0,fmax(ly-y,y-hy));
        if (dx*dx+dy*dy>upper_reach2) continue;
        const double fx=fmax(fabs(lx-x),fabs(hx-x)), fy=fmax(fabs(ly-y),fabs(hy-y));
        if (fx*fx+fy*fy<=lower_reach2) {
            lower=fmax(lower,zmax);
            upper=fmax(upper,zmax);
            continue;
        }
        if (depth==levels) {
            upper=fmax(upper,zmax);
            continue;
        }
        if (upper>lower && zmax<=upper && zmax<=lower+tolerance) continue;
        const int width2=width*2, offset2=(width2*width2-1)/3;
        const int x2=2*px, y2=2*py;
        const unsigned prefix=(unsigned)(depth+1)<<28;
        unsigned selected[4];
        double priority[4];
        int count=0;
        for (int child=0; child<4; ++child) {
            const int cx=x2+(child&1), cy=y2+(child>>1);
            const double value=tree[offset2+cy*width2+cx];
            if (value<=lower) continue;
            int insertion=count++;
            while (insertion>0 && value<priority[insertion-1]) {
                selected[insertion]=selected[insertion-1];
                priority[insertion]=priority[insertion-1];
                --insertion;
            }
            selected[insertion]=prefix|((unsigned)cy<<14)|(unsigned)cx;
            priority[insertion]=value;
        }
        for (int j=0; j<count; ++j) stack[size++]=selected[j];
    }
    *enclosed=lower-1e-9;
    return upper;
}


// A closed ray parallel to the projected z axis. Adjacent triangles use
// the same projected vertex coordinates on both sides of a shared edge.
__device__ double cross2(double ax,double ay,double bx,double by) {
    const double product=ay*bx;
    return fma(ax,by,-product) + fma(-ay,bx,product);
}

__device__ double collinear_edge_top(Point a, Point b, double x, double y, double guard) {
    const Point d=sub(b,a);
    const double size=fmax(fabs(d.x),fabs(d.y));
    if (size==0.)
        return (fabs(x-a.x)<=guard && fabs(y-a.y)<=guard) ? fmax(a.z,b.z) : -INFINITY;
    const double u=fabs(d.x)>=fabs(d.y) ? (x-a.x)/d.x : (y-a.y)/d.y;
    if (u < -guard/size || u > 1.+guard/size) return -INFINITY;
    const double t=fmax(0.,fmin(1.,u));
    if (fabs(fma(t,d.x,a.x)-x)>guard || fabs(fma(t,d.y,a.y)-y)>guard) return -INFINITY;
    return fma(t,d.z,a.z);
}

__device__ double ray_triangle_top(const Triangle &t,double x,double y,double guard) {
    const double wa=cross2(t.b.x-x,t.b.y-y,t.c.x-x,t.c.y-y);
    const double wb=cross2(t.c.x-x,t.c.y-y,t.a.x-x,t.a.y-y);
    const double wc=cross2(t.a.x-x,t.a.y-y,t.b.x-x,t.b.y-y);
    const double det=cross2(t.ab.x,t.ab.y,t.ac.x,t.ac.y);
    if (det!=0.) {
        const double side=copysign(1.,det);
        if (wa*side>=0. && wb*side>=0. && wc*side>=0.) {
            const double sum=wa+wb+wc;
            if (sum!=0.)
                return fma(wb/sum,t.ab.z,fma(wc/sum,t.ac.z,t.a.z));
        }
    }
    // Shared edge / projected vertical face. Keep the highest endpoint
    // when the vertical ray overlaps a vertical edge in three dimensions.
    return fmax(collinear_edge_top(t.a,t.b,x,y,guard),
                fmax(collinear_edge_top(t.b,t.c,x,y,guard),collinear_edge_top(t.c,t.a,x,y,guard)));
}

extern "C" __global__
void highest_ray(const double* xy,int count,const double* vertices,const int* faces,
                 const int* nodes,const double* bounds,double guard,double* result) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const double x=xy[2*i], y=xy[2*i+1];
    int stack[48],size=1;
    stack[0]=0;
    double best=-INFINITY;
    while(size) {
        const int idx=stack[--size];
        const double *box=bounds+5*idx;
        if(x<box[0]-guard || x>box[2]+guard || y<box[1]-guard || y>box[3]+guard || box[4]<best) continue;
        const int *node=nodes+4*idx;
        if(node[0]<0) {
            for (int k=node[2]; k<node[3]; ++k)
                best=fmax(best,ray_triangle_top(read_triangle(vertices,faces,k),x,y,guard));
        } else {
            int first=node[0],second=node[1];
            if(bounds[5*first+4]<bounds[5*second+4]) {int v=first;first=second;second=v;}
            stack[size++]=second;stack[size++]=first;
        }
    }
    result[i]=best;
}

extern "C" __global__
void disk_tops(const double* xy,int count,const double* vertices,const int* faces,
               const int* nodes,const double* bounds,const double* tree,int n,int levels,
               double x0,double y0,double pitch,double radius,double length,double tol,
               bool force_exact,double* result,unsigned int* fallback) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const double x=xy[2*i], y=xy[2*i+1];
    double low=-INFINITY;
    double upper=raster_disk_upper(tree,n,levels,x0,y0,pitch,x,y,radius,tol,&low);
    if(force_exact || upper-low>tol) {
        atomicAdd(fallback,1u);
        upper=exact_disk_bvh(vertices,faces,nodes,bounds,x,y,radius,low)+1e-10;
    }
    result[i]=upper-length;
}
