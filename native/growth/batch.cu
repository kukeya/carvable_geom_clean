// Each thread owns one source. A bounded workspace overflows explicitly;
// the driver retries only that source with a larger map.
__device__ int slot_for(int node, const int *map, const int *ids, int stride, int size) {
    unsigned h = (unsigned(node) * 2654435761u) & (size-1);
    while (map[h*stride] >= 0 && ids[map[h*stride]*stride] != node)
        h = (h+1) & (size-1);
    return h*stride;
}
__device__ bool earlier(int a, int b, const double *d, const int *ids, int stride) {
    return d[a*stride] < d[b*stride] ||
        (d[a*stride] == d[b*stride] && ids[a*stride] < ids[b*stride]);
}
extern "C" __global__ void walks(int n, int cap, const int *off, const int *adj,
        const double *edge, const int *seeds, const double *limit,
        int *maps, int *orders, double *dist, int *heaps, int *positions, int *sizes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int *map=maps+i,*ids=orders+i,*heap=heaps+i,*pos=positions+i;
    double *d=dist+i;
    int seed=seeds[i],used=1,open=1;
    map[slot_for(seed,map,ids,n,cap*2)]=0;
    ids[0]=seed;d[0]=0;heap[0]=0;pos[0]=0;
    while(open) {
        int old=heap[0], tail=heap[(--open)*n],p=0;
        if(open) {
            while(2*p+1<open) {
                int c=2*p+1;
                if(c+1<open && earlier(heap[(c+1)*n],heap[c*n],d,ids,n)) ++c;
                if(!earlier(heap[c*n],tail,d,ids,n)) break;
                heap[p*n]=heap[c*n];pos[heap[p*n]*n]=p;p=c;
            }
            heap[p*n]=tail;pos[tail*n]=p;
        }
        int u=ids[old*n];
        for(int k=off[u]; k<off[u+1]; ++k) {
            double v=__dadd_rn(d[old*n],edge[k]);
            if(v>limit[i]) continue;
            int node=adj[k],h=slot_for(node,map,ids,n,cap*2),j=map[h];
            if(j<0) {
                if(used==cap){sizes[i]=-1;return;}
                j=used++;ids[j*n]=node;map[h]=j;p=open++;
            } else {
                if(v>=d[j*n]) continue;
                p=pos[j*n];
            }
            d[j*n]=v;
            while(p>0) {
                int parent=(p-1)/2,b=heap[parent*n];
                if(!earlier(j,b,d,ids,n)) break;
                heap[p*n]=b;pos[b*n]=p;p=parent;
            }
            heap[p*n]=j;pos[j*n]=p;
        }
    }
    sizes[i]=used;
}
__device__ int find_key(const int *keys,int lo,int hi,int key) {
    int end=hi;
    while(lo<hi) {int m=lo+(hi-lo)/2;if(keys[m]<key)lo=m+1;else hi=m;}
    return lo<end && keys[lo]==key ? lo : -1;
}
// One thread per candidate (source, query). Branch membership is checked
// before reading the attached graph nodes. Binary64 arithmetic, no fast math.
extern "C" __global__ void pair_metric(int n,const int *sources,const int *queries,
        const int *patch,const int *pstart,const int *pids,const int *rstart,
        const int *rids,const double *rd,const int *qstart,const int *qnodes,
        const double *cost,const double *tangent,const double *planar_distance,
        const double *radius,const int *planar,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int s=sources[i],q=queries[i];
    out[i]=4.;
    if(tangent[i]>=3. || patch[q]<0 ||
       find_key(pids,pstart[s],pstart[s+1],patch[q])<0)return;
    double best=1./0.;
    if(planar[s]) best=planar_distance[i];
    else for(int j=qstart[q];j<qstart[q+1];++j) {
        int k=find_key(rids,rstart[s],rstart[s+1],qnodes[j]);
        if(k>=0)best=fmin(best,__dadd_rn(cost[j],rd[k]));
    }
    out[i]=fmax(tangent[i],__ddiv_rn(best,radius[s]));
}
extern "C" __global__ void envelope_max(int n,const int *ids,const double *v,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)atomicMax((unsigned long long *)(out+ids[i]),(unsigned long long)__double_as_longlong(v[i]));
}
extern "C" __global__ void incident(int n,const double *points,const double *vertices,
        const int *qstart,const int *slots,const int *offset,const int *nodes,
        int *local_nodes,double *cost) {
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=n || qstart[q]==qstart[q+1])return;
    int source=offset[slots[q]];
    for(int j=qstart[q];j<qstart[q+1];++j){
        int node=nodes[source+j-qstart[q]];
        double dx=points[q*3]-vertices[node*3];
        double dy=points[q*3+1]-vertices[node*3+1];
        double dz=points[q*3+2]-vertices[node*3+2];
        local_nodes[j]=node;
        cost[j]=sqrt(dx*dx+dy*dy+dz*dz);
    }
}
