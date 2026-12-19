#pragma once
// Trainable FP32 fused mathematical port of formal Loss_torch.py, N50 uniform ablation p1/m0.
// Not an official CUSF implementation. No global N-by-P workspaces.
#include <math.h>
#include <cmath>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__)
#define PCNET_LK_INLINE __device__ __forceinline__
#define PCNET_LK_TABLE static __device__ __constant__
#else
#define PCNET_LK_INLINE inline
#define PCNET_LK_TABLE static const
#endif

namespace pcnet_logk50_uniform {
struct Result { float value,dnu,dz; };
enum Branch { INVALID=-1,INTEGRAL=0,MU3=1,MU20=2,U4=3,U6=4,U9=5,U13=6 };

struct Dual2 {
    float value,dnu,dz;
    PCNET_LK_INLINE Dual2(float v=0.0f,float n=0.0f,float z=0.0f):value(v),dnu(n),dz(z){}
    PCNET_LK_INLINE Dual2& operator+=(Dual2 b) {value+=b.value;dnu+=b.dnu;dz+=b.dz;return *this;}
};
PCNET_LK_INLINE Dual2 operator+(Dual2 a,Dual2 b) {return Dual2(a.value+b.value,a.dnu+b.dnu,a.dz+b.dz);}
PCNET_LK_INLINE Dual2 operator-(Dual2 a,Dual2 b) {return Dual2(a.value-b.value,a.dnu-b.dnu,a.dz-b.dz);}
PCNET_LK_INLINE Dual2 operator-(Dual2 a) {return Dual2(-a.value,-a.dnu,-a.dz);}
PCNET_LK_INLINE Dual2 operator*(Dual2 a,Dual2 b) {
    return Dual2(a.value*b.value,a.dnu*b.value+a.value*b.dnu,a.dz*b.value+a.value*b.dz);
}
PCNET_LK_INLINE Dual2 operator/(Dual2 a,Dual2 b) {
    const float q=a.value/b.value;
    return Dual2(q,(a.dnu-q*b.dnu)/b.value,(a.dz-q*b.dz)/b.value);
}
PCNET_LK_INLINE float scalar(float a) {return a;}
PCNET_LK_INLINE float scalar(Dual2 a) {return a.value;}
PCNET_LK_INLINE float lk_log(float a) {return logf(a);}
PCNET_LK_INLINE Dual2 lk_log(Dual2 a) {return Dual2(logf(a.value),a.dnu/a.value,a.dz/a.value);}
PCNET_LK_INLINE float lk_sqrt(float a) {return sqrtf(a);}
PCNET_LK_INLINE Dual2 lk_sqrt(Dual2 a) {
    const float s=sqrtf(a.value),scale=0.5f/s;
    return Dual2(s,scale*a.dnu,scale*a.dz);
}
PCNET_LK_INLINE float lk_abs(float a) {return fabsf(a);}
PCNET_LK_INLINE Dual2 lk_abs(Dual2 a) {
    const float sign=a.value>0.0f?1.0f:(a.value<0.0f?-1.0f:0.0f);
    return Dual2(fabsf(a.value),sign*a.dnu,sign*a.dz);
}
PCNET_LK_INLINE float powi(float a,int n) {return n==0?1.0f:powf(a,float(n));}
PCNET_LK_INLINE Dual2 powi(Dual2 a,int n) {
    if(n==0)return Dual2(1.0f);
    const float val=powf(a.value,float(n));
    const float scale=float(n)*powf(a.value,float(n-1));
    return Dual2(val,scale*a.dnu,scale*a.dz);
}

#include "generated_uniform_tables.cuh"

PCNET_LK_INLINE bool finite(float a) {
#if defined(__CUDA_ARCH__)
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}
// Torch evaluates mask multiplication and addition as separate FP32 kernels.
// Explicit round-to-nearest operations prevent nvcc FMA changing a seam bit.
PCNET_LK_INLINE float mask_madd(float a,float b,float c) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(__fmul_rn(a,b),c);
#else
    const volatile float product=a*b;
    return product+c;
#endif
}
PCNET_LK_INLINE int branch_id(float nu,float z) {
    if(!(finite(nu)&&finite(z)&&z>0.0f))return INVALID;
    const float v=fabsf(nu),mask_v=v==0.0f?1e-30f:v;
    const float lz=logf(z),lv=logf(mask_v);
    if(((z>1400.0f)&&(mask_v<3.05f))||((mask_madd(0.6229f,lz,-3.2318f)>lv)&&(mask_v>3.1f)))return MU3;
    if(((z>30.0f)&&(mask_v<15.3919f))||((mask_madd(0.5113f,lz,0.7939f)>lv)&&(z>59.6925f)))return MU20;
    if(((z>274.2377f)&&(v>0.3f))||(v>163.6993f))return U4;
    if(((z>84.4153f)&&(v>0.46f))||(v>56.9971f))return U6;
    if(((z>35.9074f)&&(v>0.6f))||(v>20.1534f))return U9;
    if(((z>19.6931f)&&(v>0.7f))||(v>12.6964f))return U13;
    return INTEGRAL;
}

PCNET_LK_INLINE float digamma_positive(float x) {
    float r=0.0f;
    while(x<10.0f){r-=1.0f/x;x+=1.0f;}
    const float q=1.0f/x,q2=q*q;
    const float tail=q2*(1.0f/12.0f-q2*(1.0f/120.0f-q2*(1.0f/252.0f-
        q2*(1.0f/240.0f-q2*(1.0f/132.0f-q2*(691.0f/32760.0f-q2/12.0f))))));
    return r+logf(x)-0.5f*q-tail;
}

template<class T> PCNET_LK_INLINE T mu_value(T v,T z,int K) {
    const T pi(3.1415926535897932384626433832795f);
    const T mu=T(4.0f)*v*v;
    const T base=T(0.5f)*(lk_log(pi)-lk_log(T(2.0f)*z))-z;
    T term(1.0f),series(1.0f);
    for(int k=1;k<=K;++k) {
        const T odd(float(2*k-1));
        const T factor=(mu-odd*odd)/(T(float(k))*T(8.0f)*z);
        // Product-rule recurrence remains valid when a factor is exactly zero.
        term=term*factor;series+=term;
    }
    // Match source masked assignment: replaced value has zero derivative.
    if(scalar(series)==0.0f)series=T(1e-8f);
    return base+lk_log(lk_abs(series));
}

template<class T> PCNET_LK_INLINE T u_value(T v,T z,int K) {
    if(scalar(v)==0.0f)v=T(1e-8f);
    const T pi(3.1415926535897932384626433832795f),one(1.0f);
    const T invv=one/v,xp=z/v;
    const T x1p=one+powi(xp,2),s=lk_sqrt(x1p),t=one/s;
    const T eta=s+lk_log(xp/(one+s));
    const T base=T(0.5f)*(lk_log(pi)-lk_log(T(2.0f)*v))-v*eta-T(0.25f)*lk_log(x1p);
    T correction=u_correction(t,invv,K);
    // Source replaces correction S==0, not total 1+S==0.
    if(scalar(correction)==0.0f)correction=T(1e-8f);
    return base+lk_log(lk_abs(one+correction));
}

struct ValueSum {
    float maximum,mass;
    PCNET_LK_INLINE ValueSum(float g,float h):maximum(fmaxf(g,h)),mass(expf(g-maximum)+expf(h-maximum)){}
    PCNET_LK_INLINE void add(float g,float h) {
        const float next=fmaxf(maximum,fmaxf(g,h));
        if(next>maximum){mass*=expf(maximum-next);maximum=next;}
        mass+=expf(g-maximum)+expf(h-maximum);
    }
};
struct ScoreSum {
    float maximum,mass,sum_nu,sum_z;
    PCNET_LK_INLINE ScoreSum(float g,float h,float gv,float hv,float sx):maximum(fmaxf(g,h)) {
        const float wg=expf(g-maximum),wh=expf(h-maximum);
        mass=wg+wh;sum_nu=wg*gv+wh*hv;sum_z=(wg+wh)*sx;
    }
    PCNET_LK_INLINE void add(float g,float h,float gv,float hv,float gz,float hz) {
        const float next=fmaxf(maximum,fmaxf(g,h));
        if(next>maximum) {
            const float scale=expf(maximum-next);
            mass*=scale;sum_nu*=scale;sum_z*=scale;maximum=next;
        }
        const float wg=expf(g-maximum),wh=expf(h-maximum);
        mass+=wg+wh;sum_nu+=wg*gv+wh*hv;sum_z+=wg*gz+wh*hz;
    }
};

PCNET_LK_INLINE float integral_value(float v,float z) {
    const float beta=16.0f/(2.0f*v+1.0f),lb=logf(beta),vh=v-0.5f;
    const float H1=-1.0f+vh*logf(2.0f*z+1.0f)+kLogP,G1=lb+H1;
    ValueSum sum(G1,H1);
    #pragma unroll 1
    for(int i=0;i<49;++i) {
        const float u=kU[i],lu=kLogU[i],q=powf(u,beta),lj=kLogJac[i];
        const float w=(i&1)?kLog2:kLog4;
        const float G=lj+lb-q+vh*logf(2.0f*z+q)+7.0f*lu+w;
        const float H=lj-powf(u,-1.0f)+(-2.0f*v-1.0f)*lu+vh*logf(2.0f*z*u+1.0f)+w;
        sum.add(G,H);
    }
    const float base=0.5f*logf(3.1415926535897932384626433832795f)-lgammaf(v+0.5f)-v*logf(2.0f*z)-z;
    return base+(sum.maximum-kLog150+logf(sum.mass));
}

// Derivatives with respect to nonnegative v and positive z, before abs/sign.
PCNET_LK_INLINE Result integral_with_grads(float v,float z) {
    const float denom=2.0f*v+1.0f,beta=16.0f/denom,beta_v=-2.0f*beta/denom;
    const float lb=logf(beta),vh=v-0.5f,le=logf(2.0f*z+1.0f);
    const float H1=-1.0f+vh*le+kLogP,G1=lb+H1;
    ScoreSum sum(G1,H1,beta_v/beta+le,le,2.0f*vh/(2.0f*z+1.0f));
    #pragma unroll 1
    for(int i=0;i<49;++i) {
        const float u=kU[i],lu=kLogU[i],q=powf(u,beta),qv=q*beta_v*lu,lj=kLogJac[i];
        const float A=2.0f*z+q,B=2.0f*z*u+1.0f,lA=logf(A),lB=logf(B);
        const float w=(i&1)?kLog2:kLog4;
        const float G=lj+lb-q+vh*lA+7.0f*lu+w;
        const float H=lj-powf(u,-1.0f)+(-2.0f*v-1.0f)*lu+vh*lB+w;
        const float gv=beta_v/beta+lA+qv*(vh/A-1.0f),hv=-2.0f*lu+lB;
        sum.add(G,H,gv,hv,2.0f*vh/A,2.0f*u*vh/B);
    }
    const float base=0.5f*logf(3.1415926535897932384626433832795f)-lgammaf(v+0.5f)-v*logf(2.0f*z)-z;
    Result result;
    result.value=base+(sum.maximum-kLog150+logf(sum.mass));
    result.dnu=-digamma_positive(v+0.5f)-logf(2.0f*z)+sum.sum_nu/sum.mass;
    result.dz=-v/z-1.0f+sum.sum_z/sum.mass;
    return result;
}

PCNET_LK_INLINE float eval_value(float nu,float z) {
    const int branch=branch_id(nu,z);
    if(branch==INVALID)return nanf("");
    const float v=fabsf(nu);
    if(branch==MU3)return mu_value(v,z,3);
    if(branch==MU20)return mu_value(v,z,20);
    if(branch==U4)return u_value(v,z,4);
    if(branch==U6)return u_value(v,z,6);
    if(branch==U9)return u_value(v,z,9);
    if(branch==U13)return u_value(v,z,13);
    return integral_value(v,z);
}
PCNET_LK_INLINE Result eval_with_grads(float nu,float z) {
    const int branch=branch_id(nu,z);
    if(branch==INVALID){const float q=nanf("");return Result{q,q,q};}
    const float v=fabsf(nu);
    Result result;
    if(branch==INTEGRAL)result=integral_with_grads(v,z);
    else {
        const Dual2 vd(v,1.0f,0.0f),zd(z,0.0f,1.0f);
        Dual2 dual;
        if(branch==MU3)dual=mu_value(vd,zd,3);
        else if(branch==MU20)dual=mu_value(vd,zd,20);
        else dual=u_value(vd,zd,branch==U4?4:(branch==U6?6:(branch==U9?9:13)));
        result=Result{dual.value,dual.dnu,dual.dz};
    }
    result.dnu=nu>0.0f?result.dnu:(nu<0.0f?-result.dnu:0.0f);
    return result;
}
} // namespace pcnet_logk50_uniform

#undef PCNET_LK_INLINE
#undef PCNET_LK_TABLE
