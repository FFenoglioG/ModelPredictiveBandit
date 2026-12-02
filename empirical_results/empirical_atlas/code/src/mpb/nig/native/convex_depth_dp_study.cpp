// NIG vertex optimization with exact rounded-value dynamic programming.
#include "exact_n2_study.cpp"

using DepthFallback = int (*)(int, const double*, const double*, const double*, double, double*, double*);

static bool convex_indices(const double* mu, const double* kap, const double* r, double C) {
  for(int i=0;i<2;i++) {
    double positive=.75*C*std::sqrt(kap[i]);
    double negative=2.*kap[i]*(r[i]-mu[i]);
    // Conservative guard at the floating-point boundary.
    if(positive-negative < 1e-12*(1.+std::abs(positive)+std::abs(negative)))return false;
  }
  return true;
}

// At a fixed pair of pull counts, any continuation applies the same sequence
// of additions to every prefix. Floating-point addition is monotone, so keeping
// only the largest prefix at each count pair preserves the attainable maximum.
static double best_completion(int depth, const double indices[2][10],
                              int first_count, int second_count, double prefix) {
  double row[11];
  row[second_count]=prefix;
  const int last_column=depth-first_count;
  for(int j=second_count+1;j<=last_column;++j)row[j]=row[j-1]+indices[1][j-1];
  double best=row[last_column];
  for(int i=first_count+1;i<=depth-second_count;++i) {
    const double next=indices[0][i-1];
    row[second_count]+=next;
    for(int j=second_count+1;j<=depth-i;++j)
      row[j]=std::max(row[j]+next,row[j-1]+indices[1][j-1]);
    best=std::max(best,row[depth-i]);
  }
  return best;
}

static int depth_plan(int N,const double*mu,const double*kap,const double*r,double C,
                      DepthFallback fallback,double*q,double&value,bool&used_fallback,
                      bool save_plan=true) {
  used_fallback=!convex_indices(mu,kap,r,C);
  if(used_fallback) {
    if(!fallback)return 10;
    return fallback(N,mu,kap,r,C,q,&value);
  }
  double indices[2][10];
  for(int i=0;i<2;i++)for(int z=0;z<N;z++)indices[i][z]=index_at(mu[i],kap[i],r[i],C,z);
  const double starts_first=best_completion(N,indices,1,0,0.+indices[0][0]);
  const double starts_second=best_completion(N,indices,0,1,0.+indices[1][0]);
  const int first=starts_first>=starts_second?0:1;
  value=first==0?starts_first:starts_second;
  q[0]=first==0?1.:0.;
  q[1]=1.-q[0];
  // Reconstruct the lexicographically first maximizing vertex only when its
  // full plan is requested. Recheck the target from the actual rounded prefix:
  // rounding can make a smaller prefix tie a larger one later in the plan.
  if(save_plan) {
    int counts[2]={1-first,first};
    double prefix=0.+indices[first][0];
    for(int s=1;s<N;++s) {
      const double next_first=prefix+indices[0][counts[0]];
      const bool can_start_first=best_completion(N,indices,counts[0]+1,counts[1],next_first)==value;
      const int arm=can_start_first?0:1;
      q[s*2]=can_start_first?1.:0.;
      q[s*2+1]=1.-q[s*2];
      prefix+=indices[arm][counts[arm]++];
    }
  }
  return std::isfinite(value)?0:11;
}

extern "C" int nig_depth_plan(int N,const double*mu,const double*kap,const double*r,double C,
                              DepthFallback fallback,double*q,double*value,int*used_fallback) {
  if((N<2 || N>10)||!std::isfinite(C)||C<0.)return 1;
  for(int i=0;i<2;i++)if(!std::isfinite(mu[i]+kap[i]+r[i])||kap[i]<=0.)return 2;
  bool used=false;int code=depth_plan(N,mu,kap,r,C,fallback,q,*value,used);*used_fallback=used;return code;
}

extern "C" int nig_depth_episode(int N,int T,int G,double c,double floor,
 const double*prior,const int32_t*perm,const double*bank,uint64_t seed,int L,const int32_t*cp,
 DepthFallback fallback,uint8_t*actions,int32_t*counts,double*states,double*plans,double*info,
 double*timing,int64_t*diag,int64_t*mechanism) {
 try {
  if((N<2 || N>10)||T<2*G||G<1||L<2||cp[0]!=0||cp[L-1]!=T)return 1;
  std::mt19937_64 rng(seed);int32_t n[2]={0,0};
  double mu[2],kap[2],alpha[2],beta[2],sums[2]={0.,0.},empirical[2];
  for(int i=0;i<2;i++){int a=perm[i];mu[i]=prior[a];kap[i]=prior[2+a];alpha[i]=prior[4+a];beta[i]=prior[6+a];}
  int checkpoint=0;double decision_seconds=0.;int64_t calls=0,fractional=0,ties=0,fallbacks=0;
  int64_t correct=0,floor_correct=0,floor_wrong=0;
  auto started=std::chrono::steady_clock::now();
  for(int t=0;t<=T;t++) {
    bool saved=checkpoint<L && cp[checkpoint]==t;
    if(saved)for(int i=0;i<2;i++) {
      int a=perm[i];counts[checkpoint*2+a]=n[i];
      states[checkpoint*8+a]=mu[i];states[checkpoint*8+2+a]=kap[i];
      states[checkpoint*8+4+a]=alpha[i];states[checkpoint*8+6+a]=beta[i];
    }
    if(saved){mechanism[checkpoint*3]=correct;mechanism[checkpoint*3+1]=floor_correct;mechanism[checkpoint*3+2]=floor_wrong;}
    if(t==T)break;
    int arm=0;
    if(t<2*G)arm=t%2;
    else {
      auto before=std::chrono::steady_clock::now();
      int leader=mu[1]>mu[0]?1:0;
      double leader_sd=std::sqrt(beta[leader]/(alpha[leader]-1.));
      bool right=perm[leader]==0,bound=leader_sd<=floor;
      correct+=right;floor_correct+=right && bound;floor_wrong+=!right && bound;
      double Z=std::max(floor,leader_sd);
      double C=c*Z*std::sqrt(std::log(double(t)+2.)),q[20],value;
      for(int i=0;i<2;i++)empirical[i]=sums[i]/n[i];
      bool used=false;int code=depth_plan(N,mu,kap,empirical,C,fallback,q,value,used,saved);
      if(code)return 100+code;
      fallbacks+=used;
      double maximum=std::max(q[0],q[1]);int count=(q[0]==maximum)+(q[1]==maximum);
      int rank=std::min(count-1,int(uniform(rng)*count));
      for(int i=0;i<2;i++)if(q[i]==maximum && rank--==0){arm=i;break;}
      fractional+=(q[0]>1e-12 && q[0]<1.-1e-12);ties+=count>1;
      if(saved) {
        for(int s=0;s<N;s++)for(int i=0;i<2;i++)plans[(checkpoint*N+s)*2+perm[i]]=q[s*2+i];
        info[checkpoint*4]=value;info[checkpoint*4+1]=C;info[checkpoint*4+2]=Z;info[checkpoint*4+3]=used;
      }
      decision_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();calls++;
    }
    int physical=perm[arm];double reward=bank[n[arm]*2+physical],old=kap[arm],mean=mu[arm];
    actions[t]=physical;mu[arm]=(old*mean+reward)/(old+1.);kap[arm]=old+1.;
    alpha[arm]+=.5;beta[arm]+=.5*old/(old+1.)*(reward-mean)*(reward-mean);
    if(!std::isfinite(mu[arm]+beta[arm])||beta[arm]<=0.)return 4;
    n[arm]++;sums[arm]+=reward;if(saved)checkpoint++;
  }
  timing[0]=decision_seconds;timing[1]=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  diag[0]=calls;diag[1]=fractional;diag[2]=ties;diag[3]=fallbacks;return 0;
 }catch(...){return 99;}
}
