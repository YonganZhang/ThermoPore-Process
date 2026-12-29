// Deterministic periodic insertion probes. Distances in A, U/kB in K.
// C3 approximate rigid united atoms. Site values from Table 1 of
// https://research-portal.uu.nl/files/590276/1081.pdf .
#include <cuda_runtime.h>
struct Vec {float x,y,z;};
__device__ inline float r2(Vec a){return a.x*a.x+a.y*a.y+a.z*a.z;}
__device__ inline Vec offset(Vec p,Vec u,Vec v,float a,float b){
    return {p.x+a*u.x+b*v.x,p.y+a*u.y+b*v.y,p.z+a*u.z+b*v.z};
}
__device__ inline float pairEnergy(float d,float sig,float eps,float s,float e){
    float a=.5f*(sig+s), t=a*a/fmaxf(d,3.f),t3=t*t*t;
    return d<144.f ? 4*eps*e*t3*(t3-1.f):0.f;
}
template<bool C3>
__global__ void probe(const float *positions,const int *starts,const float *cells,
                      const float *samples,float *out,int n){
    int b=blockIdx.y,k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    auto s=samples+9*k;
    auto c=cells+9*b;
    Vec p={s[0]*c[0]+s[1]*c[3]+s[2]*c[6],s[0]*c[1]+s[1]*c[4]+s[2]*c[7],s[0]*c[2]+s[1]*c[5]+s[2]*c[8]};
    Vec u={s[3],s[4],s[5]},v={s[6],s[7],s[8]};
    float a=0,d=0,e=0,f=0,g=0,h=0;
    for(int j=starts[b];j<starts[b+1];++j){
        auto at=positions+5*j;
        Vec x={p.x-at[0],p.y-at[1],p.z-at[2]};
        float dd=r2(x);
        if(dd>(C3?184.f:144.f))continue;
        float eps=at[3],sig=at[4];
        if(C3){
            float left=r2(offset(x,u,v,1.54f,0.f));
            float right=r2(offset(x,u,v,-.627f,1.407f));
            float alkene=r2(offset(x,u,v,-.664f,1.164f));
            float common=pairEnergy(left,sig,eps,3.75f,sqrtf(98));
            a+=common+pairEnergy(dd,sig,eps,3.95f,sqrtf(46))+pairEnergy(right,sig,eps,3.75f,sqrtf(98));
            d+=common+pairEnergy(dd,sig,eps,3.77f,sqrtf(46))+pairEnergy(alkene,sig,eps,3.72f,sqrtf(85));
            e+=common+pairEnergy(dd,sig,eps,3.77f,sqrtf(46))+pairEnergy(right,sig,eps,3.72f,sqrtf(85));
            f+=common+pairEnergy(dd,sig,eps,3.95f,sqrtf(46))+pairEnergy(alkene,sig,eps,3.75f,sqrtf(98));
        }else{
            // Radial probe bank, not pure gas fits.
            a+=pairEnergy(dd,sig,eps,3.73f,sqrtf(148));
            d+=pairEnergy(dd,sig,eps,3.31f,sqrtf(80));
            e+=pairEnergy(dd,sig,eps,2.96f,sqrtf(36.7f));
            f+=pairEnergy(dd,sig,eps,4.1f,sqrtf(220));
            g+=pairEnergy(dd,sig,eps,3.55f,sqrtf(120));
            h+=pairEnergy(dd,sig,eps,3.95f,sqrtf(180));
        }
    }
    auto o=out+b*n*(C3?4:6)+k;
    o[0]=a;o[n]=d;o[2*n]=e;o[3*n]=f;
    if(!C3){o[4*n]=g;o[5*n]=h;}
}
extern "C" int insertion(const float* at,const int* start,const float* cell,const float* s,float* y,int n,int m,int c3,cudaStream_t stream){
    dim3 grid((n+127)/128,m);
    if(c3)probe<true><<<grid,128,0,stream>>>(at,start,cell,s,y,n);
    else probe<false><<<grid,128,0,stream>>>(at,start,cell,s,y,n);
    return cudaGetLastError();
}
