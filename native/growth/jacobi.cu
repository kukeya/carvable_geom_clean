
extern "C" __global__ void jacobi(const double* d, const bool* fixed,
    double* out, const int nx, const int ny, const int nz, const double h) {
    long long n=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=(long long)nx*ny*nz) return;
    if(fixed[n]) {out[n]=d[n]; return;}
    int k=n%nz, j=(n/nz)%ny, i=n/((long long)ny*nz);
    double a=fmin(d[n-(i>0?ny*nz:0)],d[n+(i<nx-1?ny*nz:0)]);
    double b=fmin(d[n-(j>0?nz:0)],d[n+(j<ny-1?nz:0)]);
    double c=fmin(d[n-(k>0?1:0)],d[n+(k<nz-1?1:0)]);
    double t;
    if(a>b){t=a;a=b;b=t;} if(b>c){t=b;b=c;c=t;} if(a>b){t=a;a=b;b=t;}
    double v=a+h;
    if(v>b) {
        v=.5*(a+b+sqrt(fmax(0.,2*h*h-(a-b)*(a-b))));
        if(v>c) {
            double s=a+b+c;
            v=(s+sqrt(fmax(0.,s*s-3*(a*a+b*b+c*c-h*h))))/3.;
        }
    }
    out[n]=v<d[n]?v:d[n];
}
