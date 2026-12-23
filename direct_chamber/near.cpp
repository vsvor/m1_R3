// Numerical separation oracle. The exact Python checker is independent.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
using namespace std;
struct P{double x[3];};
struct Node{P lo,hi; double r; int a,b,l=-1,right=-1;};
struct Tree {
 const P *p; int n; vector<int> order; vector<Node> nodes;
 Tree(const P* q,int k):p(q),n(k),order(k){
  iota(order.begin(),order.end(),0);
  nodes.reserve(k); build(0,n);
 }
 static double norm2(P z){return z.x[0]*z.x[0]+z.x[1]*z.x[1]+z.x[2]*z.x[2];}
 int build(int a,int b){
  int idx=nodes.size(); Node t{p[order[a]],p[order[a]],0.,a,b};
  for(int k=a;k<b;k++){
   P z=p[order[k]];
   for(int i=0;i<3;i++){t.lo.x[i]=min(t.lo.x[i],z.x[i]);t.hi.x[i]=max(t.hi.x[i],z.x[i]);}
   t.r=max(t.r,norm2(z));
  }
  nodes.push_back(t);
  if(b-a>16){
   int ax=0;
   for(int i=1;i<3;i++)if(t.hi.x[i]-t.lo.x[i]>t.hi.x[ax]-t.lo.x[ax])ax=i;
   int h=(a+b)/2;
   nth_element(order.begin()+a,order.begin()+h,order.begin()+b,[&](int i,int j){return p[i].x[ax]<p[j].x[ax];});
   int l=build(a,h),r=build(h,b);
   nodes[idx].l=l;nodes[idx].right=r;
  }
  return idx;
 }
 void query(int k,P z,double R,int i,double& best,int& bestj,bool all,vector<int64_t>& v)const{
  const Node &s=nodes[k]; double upper=2*(R+s.r);
  for(int ax=0;ax<3;ax++){
   double g=max({z.x[ax]-s.hi.x[ax],s.lo.x[ax]-z.x[ax],0.});
   upper-=g*g;
  }
  if(upper<best-1.e-13)return;
  if(s.l>=0){
   query(s.l,z,R,i,best,bestj,all,v);query(s.right,z,R,i,best,bestj,all,v);
  }else{
   for(int t=s.a;t<s.b;t++){
    int j=order[t];
    double a=z.x[0]+p[j].x[0],b=z.x[1]+p[j].x[1],c=z.x[2]+p[j].x[2];
    double d=a*a+b*b+c*c;
    if(d>best){
     if(all){if(i<=j)v.push_back((int64_t)i*n+j);}
     else {best=d;bestj=j;}
    }
   }
  }
 }
};
extern "C" int64_t nearpairs(const P* p,int n,double margin,int64_t* out,int64_t capacity,double* xmax){
 try{
  Tree tree(p,n); vector<int64_t> v;
  double worst=1.;
  for(int i=0;i<n;i++){
   P z=p[i];z.x[1]*=-1;
   int j=-1;double best=1.-margin;
   tree.query(0,z,Tree::norm2(z),i,best,j,margin>0,v);
   if(!margin && j>=0){
    worst=max(worst,best);
    if(best>1+1.e-10)v.push_back((int64_t)min(i,j)*n+max(i,j));
   }
  }
  *xmax=worst-1.;
  if(v.size()>size_t(capacity))return -(int64_t)v.size();
  copy(v.begin(),v.end(),out);return v.size();
 } catch(...){return 0x7fffffffffffffffLL;}
}
