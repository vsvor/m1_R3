// Exact chamber diameter, integer coordinates (x,sqrt(3)y,z).
// All inputs checked <=10^13, so sums of squared differences fit __int128.
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <cstdint>

namespace {
using I = std::int64_t;
using W = __int128_t;
using Vec = std::array<I,3>;
W sq(I a) {return W(a)*a;}
W norm(const Vec&p){return sq(p[0])+3*sq(p[1])+sq(p[2]);}
I gap(I lo,I hi,I a,I b){return std::max({I(0),lo-b,a-hi});}
struct Node{
    Vec lo,hi;
    W radius;
    int start,stop,left,right;
};
struct Tree {
    std::vector<Vec> pts;
    std::vector<Node> nodes;
    W best=0;
    int build(int first,int last){
        int id=nodes.size();
        Node v{pts[first],pts[first],0,first,last,-1,-1};
        for(int i=first;i<last;i++){
            auto p=pts[i];
            v.radius=std::max(v.radius,norm(p));
            for(int k=0;k<3;k++){
                v.lo[k]=std::min(v.lo[k],p[k]);
                v.hi[k]=std::max(v.hi[k],p[k]);
            }
        }
        nodes.push_back(v);
        if(last-first>12){
            int axis=0;
            for(int k=1;k<3;k++)if(v.hi[k]-v.lo[k]>v.hi[axis]-v.lo[axis])axis=k;
            int mid=(last+first)/2;
            std::nth_element(pts.begin()+first,pts.begin()+mid,pts.begin()+last,
                [axis](const Vec&a,const Vec&b){return a[axis]<b[axis];});
            int l=build(first,mid),r=build(mid,last);
            nodes[id].left=l;nodes[id].right=r;
        }
        return id;
    }
    void visit(int a,int b){
        const auto&v=nodes[a];const auto&w=nodes[b];
        W upper=2*(v.radius+w.radius)
            -sq(gap(v.lo[0],v.hi[0],w.lo[0],w.hi[0]))
            -3*sq(gap(v.lo[1],v.hi[1],-w.hi[1],-w.lo[1]))
            -sq(gap(v.lo[2],v.hi[2],w.lo[2],w.hi[2]));
        if(upper<=best)return;
        if(a==b&&v.left>=0){
            visit(v.left,v.left);visit(v.right,v.right);visit(v.left,v.right);
        }else if(v.left>=0&&v.stop-v.start>=w.stop-w.start){
            visit(v.left,b);visit(v.right,b);
        }else if(w.left>=0){
            visit(a,w.left);visit(a,w.right);
        }else{
            for(int i=v.start;i<v.stop;i++)for(int j=w.start;j<w.stop;j++){
                const auto&p=pts[i];const auto&q=pts[j];
                best=std::max(best,sq(p[0]+q[0])+3*sq(p[1]-q[1])+sq(p[2]+q[2]));
            }
        }
    }
};
}
extern "C" int exact_chamber(int n,const I*data,std::uint64_t*out){
    if(n<1||n>10000000)return -1;
    Tree t;
    for(int i=0;i<n;i++){
        Vec p{};
        for(int k=0;k<3;k++){
            p[k]=data[3*i+k];
            if(p[k]>10000000000000LL||p[k]<-10000000000000LL)return -2;
        }
        t.best=std::max(t.best,4*(sq(p[0])+sq(p[2])));
        t.pts.push_back(p);
    }
    t.build(0,n);t.visit(0,0);
    out[0]=std::uint64_t(t.best);
    out[1]=std::uint64_t(t.best>>64);
    return 0;
}
