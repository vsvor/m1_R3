#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
using namespace std;
struct V {
 double x,y,z;
 V mirrored() const {return {x,-y,z};}
 V operator+(const V&t) const {return {x+t.x,y+t.y,z+t.z};}
 V operator-(const V&t) const {return {x-t.x,y-t.y,z-t.z};}
 V operator*(double c) const {return {x*c,y*c,z*c};}
 double dot(const V&t) const {return x*t.x+y*t.y+z*t.z;}
 double sq() const {return dot(*this);}
 double get(int j)const {return j==0?x:j==1?y:z;}
};
struct Tree {
 V *pt;
 struct Node{
   int from,to,l,r;
   V lo,hi;
   double r2;
 };
 vector<Node> ns;
 vector<int> ids,leaf,parent;
 Tree(V*P,int n):pt(P),ids(n),leaf(n) {for(int i=0;i<n;i++)ids[i]=i;build(0,n,-1);}
 int build(int a,int b,int par) {
  int idx=ns.size(); parent.push_back(par);
  ns.push_back({a,b,-1,-1,{2,2,2},{-2,-2,-2},0});
  for(int i=a;i<b;i++)insert(idx,pt[ids[i]]);
  if(b-a<=16) {for(int i=a;i<b;i++)leaf[ids[i]]=idx;return idx;}
  V d=ns[idx].hi-ns[idx].lo;
  int k=d.x>d.y?(d.x>d.z?0:2):(d.y>d.z?1:2);
  int m=(a+b)/2;
  nth_element(ids.begin()+a,ids.begin()+m,ids.begin()+b,[&](int i,int j){return pt[i].get(k)<pt[j].get(k);});
  int l=build(a,m,idx),r=build(m,b,idx);
  ns[idx].l=l;ns[idx].r=r;
  return idx;
 }
 void insert(int id,V v) {
  auto&t=ns[id];
  t.lo={min(v.x,t.lo.x),min(v.y,t.lo.y),min(v.z,t.lo.z)};
  t.hi={max(v.x,t.hi.x),max(v.y,t.hi.y),max(v.z,t.hi.z)};
  t.r2=max(t.r2,v.sq());
 }
 void update(int i, V v) {
  pt[i]=v;
  for(int j=leaf[i];j>=0;j=parent[j])insert(j,v);
 }
 static double sep(double x,double l,double h){double a=max(0.,max(l-x,x-h));return a*a;}
 void query(int idx, V p, V dir, double& s,V& limit, double rad2) {
  Node&t=ns[idx];
  double test=2*(limit.sq()+t.r2)-rad2;
  if(test<0)return;
  V m=limit.mirrored();
  if(sep(m.x,t.lo.x,t.hi.x)+sep(m.y,t.lo.y,t.hi.y)+sep(m.z,t.lo.z,t.hi.z)>test)return;
  if(t.l<0){
   for(int j=t.from;j<t.to;++j) {
    V op=pt[ids[j]].mirrored();
    V c=op+limit;
    if(c.sq()<=rad2)continue;
    V d=op+p;
    double dot=d.dot(dir);
    s=-dot+sqrt(max(0.,dot*dot+rad2-d.sq()));
    s=max(s,0.);
    limit=p+dir*s;
   }
  } else {
   query(t.l,p,dir,s,limit,rad2);
   query(t.r,p,dir,s,limit,rad2);
  }
 }
};
extern "C" void expand(int cnt, int first, V*pts, V*dirs, double*limits, int*order, int updates, double margin) {
 Tree tr(pts,cnt);
 for(int j=0;j<cnt-first;++j){
  int k=order[j],i=first+k;
  V dir=dirs[k], p=pts[i], lim=p+dir*limits[k];
  tr.query(0,p,dir,limits[k],lim,1-margin);
  if(updates)tr.update(i,lim);
 }
}
