
extern "C" __global__ void near_changed(const int* xyz,const double* radii,int n,
 const int* tree,int leaves, unsigned char* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    // Doubled integer coordinates make half-integer voxel centers exact.
    int x[3];for(int j=0;j<3;++j)x[j]=2*xyz[3*i+j];
    double r2=radii[i]*radii[i];
    int stack[64],size=1; stack[0]=1;out[i]=0;
    while(size){
        int node=stack[--size];const int* b=tree+6*node;
        if(b[0]>b[3])continue;
        double sq=0.;
        for(int j=0;j<3;++j){double u=fmax(fmax(double(b[j]-x[j]),double(x[j]-b[3+j])),0.);sq+=u*u;}
        if (sq>r2)continue;
        if(node>=leaves){out[i]=1;return;}
        stack[size++]=2*node+1;stack[size++]=2*node;
    }
}
