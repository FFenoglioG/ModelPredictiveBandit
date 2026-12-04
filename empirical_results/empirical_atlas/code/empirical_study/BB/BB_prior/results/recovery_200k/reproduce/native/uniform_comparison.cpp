// Three-policy orchestration only. The constrained N=2 planner and log-space
// TS sampler are included unchanged from the separately named earlier backend.
#include "kb_optimal_study.cpp"

extern "C" int bb_uniform_episode(int m,int T,const int32_t*Gs,const double*cvs,
 const double*a0,const double*b0,const int32_t*perm,const uint8_t*bank,
 const uint64_t*seeds,int L,const int32_t*cp,uint8_t*actions,uint8_t*rewards,
 int32_t*snapshots,double*plans,double*info,double*timing,int64_t*diagnostics) {
 try {
  if(m!=2 || T<m*std::max(Gs[0],Gs[1]) || L<2 || cp[0]!=0 || cp[L-1]!=T) return 1;
  for(int p=0;p<3;p++) {
    std::mt19937_64 rng(seeds[p]);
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
      if(p<2 && t<m*Gs[p]) arm=t%m;
      else {
        auto before=std::chrono::steady_clock::now();
        for(int i=0;i<m;i++) {a[i]=a0[perm[i]]+s[i];b[i]=b0[perm[i]]+n[i]-s[i];}
        if(p<2) {
          for(int i=0;i<m;i++)r[i]=double(s[i])/n[i];
          double c=cvs[p]*std::sqrt(std::log(double(t)+2.));
          BBPlan plan=solve(m,a.data(),b.data(),r.data(),c);
          double maximum=*std::max_element(plan.q.begin(),plan.q.end());
          int count=0;bool fraction=false;
          for(int i=0;i<m;i++) {count+=plan.q[i]==maximum;fraction|=plan.q[i]>1e-12 && plan.q[i]<1.-1e-12;}
          int rank=std::min(count-1,int(uniform(rng)*count));
          for(int i=0;i<m;i++)if(plan.q[i]==maximum) {if(rank--==0){arm=i;break;}}
          decision_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
          fractional+=fraction;ties+=count>1;
          if(saved) {
            for(int i=0;i<m;i++) {
              plans[((p*L+checkpoint)*2)*m+perm[i]]=plan.q[i];
              plans[((p*L+checkpoint)*2+1)*m+perm[i]]=i==plan.last?1.:0.;
            }
            info[(p*L+checkpoint)*3]=plan.value;
            info[(p*L+checkpoint)*3+1]=c;
            info[(p*L+checkpoint)*3+2]=plan.residual;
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
    timing[p*2]=decision_seconds;
    timing[p*2+1]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    diagnostics[p*3]=calls;diagnostics[p*3+1]=fractional;diagnostics[p*3+2]=ties;
  }
  return 0;
 }catch(...){return 99;}
}
