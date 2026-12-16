// Conservative volume guards on a world-aligned octree. A set output bit
// means that this component still needs a final-field test.
extern "C" __global__ void possible_components(
    const double *q, const double *u, int n, const double *box, const int *children,
    int roots, double radius, double length, double holder, double tolerance,
    unsigned char *flags) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    const double *p=q+3*i, *d=u+3*i;
    int stack[128], top=0, maybe=0;
    for(int r=0;r<roots;++r) stack[top++]=r;
    while(top && maybe!=3) {
        int node=stack[--top], child=children[node];
        if(child==-1) continue; // certified exterior
        const double *b=box+4*node;
        double x=b[0]-p[0], y=b[1]-p[1], z=b[2]-p[2], h=b[3];
        double axial=x*d[0]+y*d[1]+z*d[2];
        double rx=x-axial*d[0], ry=y-axial*d[1], rz=z-axial*d[2];
        double diagonal=1.732050807569*h+1.e-9;
        double radial=sqrt(rx*rx+ry*ry+rz*rz)-diagonal;
        double axial_hi=axial+h*(fabs(d[0])+fabs(d[1])+fabs(d[2]))+1.e-9;
        bool shaft = radial<=radius-tolerance && axial_hi>=tolerance;
        bool ball = sqrt(x*x+y*y+z*z)-diagonal<=radius-tolerance;
        bool seat = radial<=holder-tolerance && axial_hi>=length+tolerance;
        int hit=(ball||shaft?1:0)|(seat?2:0);
        if(!(hit & ~maybe)) continue;
        if(child==-2) { maybe|=hit; continue; }
        if(top+8>128) { maybe=3; break; }
        for(int j=0;j<8;++j) stack[top++]=child+j;
    }
    flags[i]=(unsigned char)maybe;
}

extern "C" __global__ void strict_centers(
    const double *q, const double *u, int n, const double *box, const int *children,
    const double *phi, int roots, double radius, double length, double holder,
    double tolerance, int *witness) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    const double *p=q+3*i, *d=u+3*i;
    int stack[128], top=0;
    witness[i]=-1;
    for(int r=0;r<roots;++r) stack[top++]=r;
    while(top) {
        int node=stack[--top], child=children[node];
        if(child==-1) continue;
        const double *b=box+4*node;
        double x=b[0]-p[0], y=b[1]-p[1], z=b[2]-p[2];
        double axial=x*d[0]+y*d[1]+z*d[2];
        double rx=x-axial*d[0], ry=y-axial*d[1], rz=z-axial*d[2];
        double radial=sqrt(rx*rx+ry*ry+rz*rz);
        double ball=sqrt(x*x+y*y+z*z)-radius;
        double shaft=fmax(radial-radius,-axial);
        double seat=fmax(radial-holder,length-axial);
        double tool=fmin(ball,fmin(shaft,seat));
        if(tool < -tolerance-1.e-9 && phi[node] < -tolerance-1.e-9) {
            witness[i]=node;
            return;
        }
        if(child<0 || tool-1.732050807569*b[3] > -tolerance+1.e-9) continue;
        if(top+8>128) return;
        for(int j=0;j<8;++j) stack[top++]=child+j;
    }
}
