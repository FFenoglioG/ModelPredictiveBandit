// Adapt the repository's exact two-stage branch reduction to the two closed
// halves of the first-stage simplex. Physical arm zero has higher true mean.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include "../../../src/mpb/nig/native/exact_n2_study.cpp"

struct Index {
    double mu, mass, empirical, C, offset;
    double operator()(double z) const {
        return mu + z*(empirical-mu)/(mass+z) + C/std::sqrt(mass+offset+z);
    }
    double derivative(double z) const {
        double x=mass+z, y=x+offset;
        return mass*(empirical-mu)/(x*x)-0.5*C/(y*std::sqrt(y));
    }
    double curvature_sign(double z) const {
        double x=mass+z, y=x+offset, ratio=x/y;
        return .75*C*std::sqrt(y)*ratio*ratio*ratio-2*mass*(empirical-mu);
    }
};

// For terminal arm j the branch is linear in first weight z on j, plus
// I_j(z). Curvature sign is increasing. Maxima occur at an endpoint or
// at the (at most one) derivative root on the concave part.
static void values(const Index* idx, const double* initial, double* v) {
    double mixed=initial[0]+initial[1];
    v[0]=std::max(mixed,initial[0]+idx[0](1.));
    v[1]=std::max(mixed,initial[1]+idx[1](1.));
    for (int j=0;j<2;++j) {
        const Index& f=idx[j];
        // Under convexity the unrestricted middle cannot beat the endpoints,
        // but the midpoint can still maximize an action-restricted half.
        double middle=.5*(initial[0]+initial[1])+f(.5);
        for (int arm=0;arm<2;++arm) v[arm]=std::max(v[arm],middle);
        if (f.curvature_sign(0.)>=0.) continue;
        const double slope=initial[j]-initial[1-j];
        auto derivative=[&](double z){return slope+f.derivative(z);};
        if (derivative(0.)<=0.) continue;
        double end=1.;
        if (f.curvature_sign(1.)>0.) end=root([&](double z){return f.curvature_sign(z);},0.,1.);
        if (derivative(end)>=0.) continue;
        double z=root(derivative,0.,end);
        double value=initial[1-j]+z*slope+f(z);
        if (z>=.5) v[j]=std::max(v[j],value);
        if (z<=.5) v[1-j]=std::max(v[1-j],value);
    }
}

extern "C" void halves(const double* mu,const double* mass,const double* r,double C,int bb,double* v) {
    Index idx[2]; double initial[2];
    for(int i=0;i<2;++i) {
        idx[i]={mu[i],mass[i],r[i],C,double(bb)};
        initial[i]=idx[i](0.);
    }
    values(idx,initial,v);
}

extern "C" void episode(int bb,int T,int G,double c,double floor,const double* prior,
    double prior_mass,const double* bank,int first_label,uint64_t seed,int depth,
    int* counts,double* witness) {
    // priors are physical-arm means. BB has common total mass; NIG has common
    // kappa, alpha=3,beta=2. Round-robin warm-up follows randomized labels.
    int n[2]{};
    double mu[2]{prior[0],prior[1]}, beta[2]{2.,2.}, sum[2]{};
    std::mt19937_64 rng(seed);
    for(int t=0;t<T;++t){
        int arm=(t%2)^first_label;
        if(t>=2*G){
            double C=c*std::sqrt(std::log(t+2.));
            if(!bb){
                int leader=mu[0]==mu[1]?first_label:int(mu[1]>mu[0]);
                C*=std::max(floor,std::sqrt(beta[leader]/(2.+.5*n[leader])));
            }
            Index idx[2]; double initial[2];
            for(int i=0;i<2;++i){
                idx[i]={mu[i],prior_mass+n[i],sum[i]/n[i],C,double(bb)};
                initial[i]=idx[i](0.);
            }
            double draw=uniform(rng);
            arm=initial[0]==initial[1]?(first_label ^ int(draw>=.5)):int(initial[1]>initial[0]);
            if (depth==2){
                double v[2]; values(idx,initial,v);
                double tolerance=1e-10*std::max({1.,std::abs(v[0]),std::abs(v[1])});
                if(v[1-arm]>v[arm]+tolerance){
                    bool unique=std::abs(initial[0]-initial[1])>1e-10*std::max({1.,std::abs(initial[0]),std::abs(initial[1])});
                    if(counts[0]==0) {
                        double record[]={double(t+1),double(arm),double(unique),initial[0],initial[1],
                            v[0],v[1],mu[0],mu[1],idx[0].mass,idx[1].mass,idx[0].empirical,idx[1].empirical,C};
                        std::copy(record,record+14,witness);
                    }
                    ++counts[0]; counts[1]+=unique; counts[2]+=(arm==1); arm=1-arm;
                }
            }
        }
        double x=bank[2*n[arm]+arm],k=prior_mass+n[arm];
        if(!bb) beta[arm]+=.5*k/(k+1.)*(x-mu[arm])*(x-mu[arm]);
        sum[arm]+=x; ++n[arm];
        mu[arm]=bb?(prior_mass*prior[arm]+sum[arm])/(prior_mass+n[arm]):(k*mu[arm]+x)/(k+1.);
        if(t>=T-2000) counts[3]+=arm;
        if(t+1==500) counts[4]=n[1];
        if(t+1==2000) counts[5]=n[1];
        if(t+1==10000) counts[6]=n[1];
    }
    counts[7]=n[1];
}
