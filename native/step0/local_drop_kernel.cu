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

__device__ double ball_point(Point p, double x, double y, double r2) {
    const double dx = p.x-x;
    const double dy = p.y-y;
    const double remaining = fma(-dx,dx,fma(-dy,dy,r2));
    if (remaining < -128.0*DBL_EPSILON*r2) return -INFINITY;
    return p.z+sqrt(fmax(0.0,remaining));
}

__device__ double ball_edge(Point a, Point b, double x, double y, double r2) {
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
    const double opt = sqrt(fmax(0.0,section2))*d.z/sqrt(len2+d.z*d.z);
    const double t = (opt-(ax*ex+ay*ey))/length;
    if (t < -128.0*DBL_EPSILON || t > 1.0+128.0*DBL_EPSILON) return -INFINITY;
    return ball_point(mul_add(a,d,fmax(0.0,fmin(t,1.0))),x,y,r2);
}

__device__ double ball_triangle(const Triangle& t, double x, double y, double radius) {
    const double r2 = radius*radius;
    double height = fmax(ball_point(t.a,x,y,r2),ball_point(t.b,x,y,r2));
    height = fmax(height,ball_point(t.c,x,y,r2));
    height = fmax(height,ball_edge(t.a,t.b,x,y,r2));
    height = fmax(height,ball_edge(t.b,t.c,x,y,r2));
    height = fmax(height,ball_edge(t.c,t.a,x,y,r2));
    if (t.n.z != 0.0) {
        const double len = sqrt(t.n.x*t.n.x+t.n.y*t.n.y+t.n.z*t.n.z);
        const double offset = copysign(radius/len,t.n.z);
        double z;
        if (inside_projected(t,x-offset*t.n.x,y-offset*t.n.y,&z))
            height = fmax(height,z+offset*t.n.z);
    }
    return height;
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

__device__ double accumulate_triangle(const Triangle& t, double x, double y, double ball,
                                      double holder, double offset, double remote,
                                      double remote_offset, double best) {
    const double lx=fmin(t.a.x,fmin(t.b.x,t.c.x)), ly=fmin(t.a.y,fmin(t.b.y,t.c.y));
    const double hx=fmax(t.a.x,fmax(t.b.x,t.c.x)), hy=fmax(t.a.y,fmax(t.b.y,t.c.y));
    const double hz=fmax(t.a.z,fmax(t.b.z,t.c.z));
    const double dx=fmax(0.0,fmax(lx-x,x-hx)), dy=fmax(0.0,fmax(ly-y,y-hy));
    const double distance2=dx*dx+dy*dy;
    const double fx=fmax(fabs(lx-x),fabs(hx-x)), fy=fmax(fabs(ly-y),fabs(hy-y));
    const double far2=fx*fx+fy*fy;
    if (ball >= 0.0 && distance2 <= ball*ball) {
        const double bound=hz+sqrt(fmax(0.0,ball*ball-distance2));
        if (bound > best) best=fmax(best,ball_triangle(t,x,y,ball));
    }
    if (remote > 0.0 && distance2 <= remote*remote && hz-remote_offset > best)
        best=fmax(best,(far2 <= remote*remote ? hz : disk_triangle(t,x,y,remote))-remote_offset);
    if (distance2 <= holder*holder && hz-offset > best)
        best=fmax(best,(far2 <= holder*holder ? hz : disk_triangle(t,x,y,holder))-offset);
    return best;
}

// Direct one-block-per-triangle scatter for small meshes.
extern "C" __global__
void scatter_stops(const double* vertices, const int* faces, double x0, double y0,
                   int nx, int ny, double spacing, double ball, double holder,
                   double offset, double remote, double remote_offset, double* heights) {
    const Triangle t = read_triangle(vertices,faces,blockIdx.x);
    const double reach=fmax(holder,fmax(ball,remote));
    const int lx=max(0,int(ceil((fmin(t.a.x,fmin(t.b.x,t.c.x))-reach-x0)/spacing)));
    const int ly=max(0,int(ceil((fmin(t.a.y,fmin(t.b.y,t.c.y))-reach-y0)/spacing)));
    const int hx=min(nx-1,int(floor((fmax(t.a.x,fmax(t.b.x,t.c.x))+reach-x0)/spacing)));
    const int hy=min(ny-1,int(floor((fmax(t.a.y,fmax(t.b.y,t.c.y))+reach-y0)/spacing)));
    if (hx<lx || hy<ly) return;
    const int width = hx-lx+1;
    const int count = width*(hy-ly+1);
    for (int i=threadIdx.x; i<count; i+=blockDim.x) {
        const int ix=lx+i%width, iy=ly+i/width;
        const double value=accumulate_triangle(t,x0+spacing*ix,y0+spacing*iy,
                                                ball,holder,offset,remote,remote_offset,-INFINITY);
        atomic_max_double(heights+iy*nx+ix,value);
    }
}

// The hierarchy computes the same extrema and prunes nodes by their exact z maxima.
extern "C" __global__
void bvh_stops(const double* vertices, const int* faces, const int* nodes,
               const double* bounds, double x0, double y0, int nx, int ny, double spacing,
               double ball, double holder, double offset, double remote,
               double remote_offset, double* heights) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nx*ny) return;
    const double x=x0+(i%nx)*spacing, y=y0+(i/nx)*spacing;
    const double reach=fmax(holder,fmax(ball,remote));
    int stack[48];
    int size=1;
    stack[0]=0;
    double best=-INFINITY;
    while (size) {
        const int index=stack[--size];
        const int* node=nodes+4*index;
        const double* box=bounds+5*index;
        const double lx=box[0], ly=box[1], hx=box[2], hy=box[3], hz=box[4];
        const double dx=fmax(0.0,fmax(lx-x,x-hx)), dy=fmax(0.0,fmax(ly-y,y-hy));
        const double distance2=dx*dx+dy*dy;
        if (distance2>reach*reach) continue;
        const double fx=fmax(fabs(lx-x),fabs(hx-x)), fy=fmax(fabs(ly-y),fabs(hy-y));
        const double far2=fx*fx+fy*fy;
        double upper=-INFINITY;
        if (far2<=holder*holder) best=fmax(best,hz-offset);
        else if (distance2<=holder*holder) upper=hz-offset;
        if (remote>0.0 && distance2<=remote*remote) {
            if (far2<=remote*remote) best=fmax(best,hz-remote_offset);
            else upper=fmax(upper,hz-remote_offset);
        }
        if (ball>=0.0 && distance2<=ball*ball)
            upper=fmax(upper,hz+sqrt(fmax(0.0,ball*ball-distance2)));
        if (upper<=best) continue;
        if (node[0]<0) {
            for (int t=node[2]; t<node[3]; ++t) {
                const Triangle tri=read_triangle(vertices,faces,t);
                best=accumulate_triangle(tri,x,y,ball,holder,offset,remote,remote_offset,best);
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
    heights[i]=best;
}

extern "C" __global__
void merge_axis(const double* columns, const double* frame, int nx, int ny,
                double xl, double yl, double spacing, double gx, double gy, double gz,
                int sy, int sz, double step, long long count, double floor_z,
                double* field) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const double x=gx+(i/(sy*(long long)sz))*step;
    const double y=gy+((i/sz)%sy)*step;
    const double z=gz+(i%sz)*step;
    const double vx=x*frame[0]+y*frame[1]+z*frame[2];
    const double vy=x*frame[3]+y*frame[4]+z*frame[5];
    const int ix=max(0,min(nx-1,int(floor((vx-xl)/spacing+0.5))));
    const int iy=max(0,min(ny-1,int(floor((vy-yl)/spacing+0.5))));
    double stop=columns[ix+iy*nx];
    const double floor_projection=(xl+ix*spacing)*frame[2]+(yl+iy*spacing)*frame[5];
    const double floor_padding=0.5*spacing*(fabs(frame[2])+fabs(frame[5]));
    if (frame[8]>0.0)
        stop=fmax(stop,(floor_z+floor_padding-floor_projection)/frame[8]);
    else if (floor_projection-floor_padding<=floor_z)
        stop=INFINITY;
    const double height=x*frame[6]+y*frame[7]+z*frame[8];
    field[i]=fmax(field[i],height-stop);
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

extern "C" __global__
void holder_pyramid_stops(const double* vertices, const int* faces, const int* nodes,
                          const double* bounds, const double* tree, int base, int levels,
                          double raster_x, double raster_y, double pitch,
                          double x0, double y0, int nx, int ny, double spacing,
                          double radius, double offset, double tolerance,
                          const unsigned int* used, double* heights, unsigned int* fallbacks) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nx*ny || !used[i]) return;
    const double x=x0+(i%nx)*spacing, y=y0+(i/nx)*spacing;
    double lower;
    double upper=raster_disk_upper(tree,base,levels,raster_x,raster_y,pitch,
                                   x,y,radius,tolerance,&lower);
    if (upper-lower>tolerance) {
        atomicAdd(fallbacks,1u);
        upper=exact_disk_bvh(vertices,faces,nodes,bounds,x,y,radius,-INFINITY)+1e-10;
    }
    heights[i]=fmax(heights[i],upper-offset);
}

extern "C" __global__
void mark_block_columns(const double* centers, const double* frame, int nblocks,
                        double halfwidth, double x0, double y0, int nx, int ny,
                        double spacing, unsigned int* used) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nblocks) return;
    const Point p=read_point(centers,i);
    const double x=p.x*frame[0]+p.y*frame[1]+p.z*frame[2];
    const double y=p.x*frame[3]+p.y*frame[4]+p.z*frame[5];
    const double rx=halfwidth*(fabs(frame[0])+fabs(frame[1])+fabs(frame[2]));
    const double ry=halfwidth*(fabs(frame[3])+fabs(frame[4])+fabs(frame[5]));
    const int xmin=max(0,int(floor((x-rx-x0)/spacing)));
    const int ymin=max(0,int(floor((y-ry-y0)/spacing)));
    const int xmax=min(nx-1,int(ceil((x+rx-x0)/spacing)));
    const int ymax=min(ny-1,int(ceil((y+ry-y0)/spacing)));
    for (int iy=ymin; iy<=ymax; ++iy)
        for (int ix=xmin; ix<=xmax; ++ix) atomicExch(used+iy*nx+ix,1u);
}

extern "C" __global__
void small_sparse_stops(const double* vertices, const int* faces, const int* nodes,
                        const double* bounds, double x0, double y0, int nx, int ny,
                        double spacing, double ball, double remote, double remote_start,
                        const unsigned int* used, double* heights) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nx*ny || !used[i]) return;
    const double x=x0+(i%nx)*spacing, y=y0+(i/nx)*spacing;
    const double reach=fmax(ball,remote);
    const double reach2=reach*reach;
    int stack[48];
    int size=1;
    stack[0]=0;
    double best=heights[i];
    while (size) {
        const int index=stack[--size];
        const int* node=nodes+4*index;
        const double* box=bounds+5*index;
        const double lx=box[0], ly=box[1], hx=box[2], hy=box[3], hz=box[4];
        if (hz+ball<=best) continue;
        const double dx=fmax(0.0,fmax(lx-x,x-hx)), dy=fmax(0.0,fmax(ly-y,y-hy));
        const double distance2=dx*dx+dy*dy;
        if (distance2>reach2) continue;
        if (distance2<=remote*remote && hz-remote_start>best) {
            const double fx=fmax(fabs(lx-x),fabs(hx-x));
            const double fy=fmax(fabs(ly-y),fabs(hy-y));
            if (fx*fx+fy*fy<=remote*remote) best=fmax(best,hz-remote_start);
        }
        const double ball_upper=distance2<=ball*ball ?
            hz+sqrt(fmax(0.0,ball*ball-distance2)) : -INFINITY;
        const double remote_upper=distance2<=remote*remote ? hz-remote_start : -INFINITY;
        if (fmax(ball_upper,remote_upper)<=best) continue;
        if (node[0]<0) {
            for (int j=node[2]; j<node[3]; ++j) {
                const Triangle t=read_triangle(vertices,faces,j);
                best=accumulate_triangle(t,x,y,ball,0.0,1e50,remote,remote_start,best);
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
    heights[i]=best;
}

extern "C" __global__
void merge_sparse_axis(const double* columns, const double* points, const double* frame,
                       double xl, double yl, int nx, int ny, double spacing,
                       int count, double* field) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Point p=read_point(points,i);
    const double vx=p.x*frame[0]+p.y*frame[1]+p.z*frame[2];
    const double vy=p.x*frame[3]+p.y*frame[4]+p.z*frame[5];
    const int ix=max(0,min(nx-1,int(floor((vx-xl)/spacing+0.5))));
    const int iy=max(0,min(ny-1,int(floor((vy-yl)/spacing+0.5))));
    const double height=p.x*frame[6]+p.y*frame[7]+p.z*frame[8];
    field[i]=fmax(field[i],height-columns[ix+iy*nx]);
}

extern "C" __global__
void pool_stop_columns_x(const double* columns, const unsigned int* used,
                         int nx, int ny, int radius, double* pooled) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nx*ny) return;
    const int x=i%nx;
    if (x<radius || x+radius>=nx) {
        pooled[i]=INFINITY;
        return;
    }
    double bound=-INFINITY;
    for (int dx=-radius; dx<=radius; ++dx) {
        const int j=i+dx;
        if (!used[j] || isnan(columns[j])) {
            bound=INFINITY;
            break;
        }
        bound=fmax(bound,columns[j]);
    }
    pooled[i]=bound;
}

extern "C" __global__
void pool_stop_columns_y(const double* along_x, int nx, int ny, int radius,
                         double* pooled) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nx*ny) return;
    const int y=i/nx;
    if (y<radius || y+radius>=ny) {
        pooled[i]=INFINITY;
        return;
    }
    double bound=-INFINITY;
    for (int dy=-radius; dy<=radius; ++dy)
        bound=fmax(bound,along_x[i+dy*nx]);
    pooled[i]=bound;
}

extern "C" __global__
void merge_sparse_axis_certificate(
    const double* columns, const double* pooled, const double* points,
    const double* frame, double xl, double yl, int nx, int ny, double spacing,
    int count, double axial_extent, double guard, double* field, double* certified) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Point p=read_point(points,i);
    const double vx=p.x*frame[0]+p.y*frame[1]+p.z*frame[2];
    const double vy=p.x*frame[3]+p.y*frame[4]+p.z*frame[5];
    const int ix=max(0,min(nx-1,int(floor((vx-xl)/spacing+0.5))));
    const int iy=max(0,min(ny-1,int(floor((vy-yl)/spacing+0.5))));
    const double height=p.x*frame[6]+p.y*frame[7]+p.z*frame[8];
    const int column=ix+iy*nx;
    field[i]=fmax(field[i],height-columns[column]);
    const double lower=height-axial_extent-pooled[column]-guard;
    certified[i]=fmax(certified[i],lower);
}
