// BB K_B rerun backend: unchanged fully relaxed N=2 planner; log-space TS.
// Fork of exact_n2_study.cpp; historical backend remains unchanged.
// This is a new numerical backend; historical policies remain unchanged.
// Compile without fast-math or fused contraction. No forced exploration override.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

struct BBPlan {
  double value=-INFINITY, residual=0.;
  std::vector<double> q;
  int last=0;
  explicit BBPlan(int m):q(m,0.){}
};

static BBPlan solve(int m,const double*a,const double*b,const double*r,double c) {
  std::vector<double> nu(m),mu(m),initial(m);
  for(int i=0;i<m;i++) {
    nu[i]=a[i]+b[i]; mu[i]=a[i]/nu[i]; initial[i]=mu[i]+c/std::sqrt(nu[i]+1.);
  }
  BBPlan best(m);
  if(m==1) {
    best.q[0]=1.; best.value=initial[0]+(a[0]+r[0])/(nu[0]+1.)+c/std::sqrt(nu[0]+2.);
    return best;
  }
  for(int j=0;j<m;j++) {
    int other=j==0?1:0;
    for(int i=0;i<m;i++) if(i!=j && initial[i]>initial[other]) other=i;
    double d=initial[j]-initial[other],v=nu[j];
    auto derivative=[&](double z) {return d+v*(r[j]-mu[j])/std::pow(v+z,2.)-c/(2.*std::pow(v+z+1.,1.5));};
    auto curvature=[&](double z) {return .75*c*std::pow(v+z,3.)/std::pow(v+z+1.,2.5)-2.*v*(r[j]-mu[j]);};
    auto root=[](auto function,double left,double right) {
      double fl=function(left);
      for(int t=0;t<52;t++) {
        double mid=(left+right)/2.,fm=function(mid);
        if(std::signbit(fm)==std::signbit(fl)) {left=mid;fl=fm;} else right=mid;
      }
      return (left+right)/2.;
    };
    double candidate[3]={0.,1.,0.}; int size=2;
    if(curvature(0.)<0.) {
      double end=curvature(1.)<=0.?1.:root(curvature,0.,1.);
      if(derivative(0.)>0. && derivative(end)<0.) candidate[size++]=root(derivative,0.,end);
    }
    for(int t=0;t<size;t++) {
      double z=candidate[t];
      double value=z*initial[j]+(1.-z)*initial[other]+(a[j]+z*r[j])/(v+z)+c/std::sqrt(v+z+1.);
      if(value>best.value) {
        best.value=value; std::fill(best.q.begin(),best.q.end(),0.);
        best.q[j]=z; best.q[other]=1.-z; best.last=j;
        best.residual=(z>0. && z<1.)?std::abs(derivative(z)):0.;
      }
    }
  }
  return best;
}

extern "C" int bb_paper_plan(int m,const double*a,const double*b,const double*r,double c,double*out) {
  if(m<1 || !std::isfinite(c) || c<=0.) return 1;
  for(int i=0;i<m;i++) if(!std::isfinite(a[i]+b[i]+r[i]) || a[i]<=0. || b[i]<=0. || r[i]<0. || r[i]>1.) return 2;
  auto p=solve(m,a,b,r,c);
  for(int i=0;i<m;i++) {out[i]=p.q[i];out[m+i]=i==p.last?1.:0.;}
  out[2*m]=p.value;out[2*m+1]=p.residual;
  return 0;
}

static double uniform(std::mt19937_64 &rng) {return double(rng()>>11)*0x1.0p-53;}
// Gamma(shape) = Gamma(shape+1) * U^(1/shape) when shape < 1.
// Work with log gamma draws to avoid underflow and rounded-to-one Beta ties.
static double log_gamma_draw(double shape,std::mt19937_64 &rng) {
  if(shape<1.) {
    std::gamma_distribution<double> g(shape+1.,1.);
    double x=g(rng),u=0.;
    while(u==0.)u=uniform(rng);
    return std::log(x)+std::log(u)/shape;
  }
  std::gamma_distribution<double> g(shape,1.);
  double x=0.;while(x==0.)x=g(rng);
  return std::log(x);
}
static double beta_logit(double a,double b,std::mt19937_64 &rng) {
  double x=log_gamma_draw(a,rng),y=log_gamma_draw(b,rng);
  return x-y;
}
extern "C" void bb_kb_beta_logit(double a,double b,uint64_t seed,int n,double*out) {
  std::mt19937_64 rng(seed);for(int i=0;i<n;i++)out[i]=beta_logit(a,b,rng);
}
extern "C" void bb_paper_beta(double a,double b,uint64_t seed,int n,double*out) {
  std::mt19937_64 rng(seed);
  for(int i=0;i<n;i++) {
    double z=beta_logit(a,b,rng);
    out[i]=z>=0.?1./(1.+std::exp(-z)):std::exp(z)/(1.+std::exp(z));
  }
}

// Bank and outputs use physical arm IDs. Internal plans use permuted labels.
// snapshots[p,checkpoint,stat,arm], stat=0 count, stat=1 success count.
// plans[checkpoint,2,physical_arm]; info[checkpoint]={value,C,residual}.
extern "C" int bb_paper_episode(int m,int T,int G,double cv,const double*a0,const double*b0,
 const int32_t*perm,const uint8_t*bank,uint64_t mpbseed,uint64_t tsseed,
 int L,const int32_t*cp,uint8_t*actions,uint8_t*rewards,int32_t*snapshots,
 double*plans,double*info,double*timing,int64_t*diagnostics) {
 try {
  if(m<2 || m>255 || T<m*G || G<1 || cv<=0. || L<2 || cp[0]!=0 || cp[L-1]!=T) return 1;
  for(int p=0;p<2;p++) {
    std::mt19937_64 rng(p==0?mpbseed:tsseed);
    std::vector<int32_t> n(m,0),s(m,0);
    std::vector<double>a(m),b(m),r(m);
    int checkpoint=0;double decision_seconds=0.;int64_t calls=0,fractional=0,ties=0;
    auto start=std::chrono::steady_clock::now();
    for(int t=0;t<=T;t++) {
      bool saved=checkpoint<L && cp[checkpoint]==t;
      if(saved) for(int i=0;i<m;i++) {
        int physical=perm[i];
        snapshots[((p*L+checkpoint)*2)*m+physical]=n[i];
        snapshots[((p*L+checkpoint)*2+1)*m+physical]=s[i];
      }
      if(t==T)break;
      int arm=0;
      if(p==0 && t<m*G) arm=t%m;
      else {
        auto before=std::chrono::steady_clock::now();
        for(int i=0;i<m;i++) {a[i]=a0[perm[i]]+s[i];b[i]=b0[perm[i]]+n[i]-s[i];}
        if(p==0) {
          for(int i=0;i<m;i++)r[i]=double(s[i])/n[i];
          double c=cv*std::sqrt(std::log(double(t)+2.));
          BBPlan plan=solve(m,a.data(),b.data(),r.data(),c);
          double maximum=*std::max_element(plan.q.begin(),plan.q.end());
          int count=0;bool fraction=false;
          for(int i=0;i<m;i++) {count+=plan.q[i]==maximum;fraction|=plan.q[i]>1e-12 && plan.q[i]<1.-1e-12;}
          int rank=std::min(count-1,int(uniform(rng)*count));
          for(int i=0;i<m;i++)if(plan.q[i]==maximum) {if(rank--==0){arm=i;break;}}
          decision_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
          fractional+=fraction;ties+=count>1;
          if(saved) {
            for(int i=0;i<m;i++) {plans[(checkpoint*2)*m+perm[i]]=plan.q[i];plans[(checkpoint*2+1)*m+perm[i]]=i==plan.last?1.:0.;}
            info[checkpoint*3]=plan.value;info[checkpoint*3+1]=c;info[checkpoint*3+2]=plan.residual;
          }
        } else {
          double maximum=-INFINITY;
          for(int i=0;i<m;i++) {double draw=beta_logit(a[i],b[i],rng);if(draw>maximum){maximum=draw;arm=i;}}
          decision_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
        }
        calls++;
      }
      int physical=perm[arm];uint8_t reward=bank[n[arm]*m+physical];
      actions[p*T+t]=physical;rewards[p*T+t]=reward;n[arm]++;s[arm]+=reward;
      if(saved)checkpoint++;
    }
    timing[p*2]=decision_seconds;timing[p*2+1]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    diagnostics[p*3]=calls;diagnostics[p*3+1]=fractional;diagnostics[p*3+2]=ties;
  }
  return 0;
 }catch(...){return 99;}
}
