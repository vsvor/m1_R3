#!/usr/bin/env python3
"""Render both HCP plates from exact surface/halfspace formulae.

Requires numpy, scipy and matplotlib. Run: python figures/draw_bodies.py
Figures are scaled orthographic views; colours identify generating surfaces,
not heights. Numerical tessellation is for illustration, not a certificate.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from scipy.spatial import ConvexHull

OUT=Path(__file__).resolve().parent
R=.5; q=np.sqrt(3/11); a=7*q/8; c=5/6; k=np.sqrt(1-c*c)
ph=np.arange(6)*np.pi/3
equ=np.c_[np.cos(ph),np.sin(ph),np.zeros(6)]
ph=np.pi/6+np.arange(3)*2*np.pi/3
up=np.c_[np.cos(ph)/np.sqrt(3),np.sin(ph)/np.sqrt(3),np.full(3,np.sqrt(2/3))]
U=np.r_[equ,up,up*[1,1,-1]]
W=-U[6:]
COL=['#86C1D1','#DFC08C','#BB806D','#47987B']
INK='#263D47'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'mathtext.fontset':'stix',
                     'pdf.fonttype':42,'text.color':INK,'axes.edgecolor':INK})

def frame(v):
    j=np.eye(3)[np.argmin(np.abs(v))]
    y=np.cross(v,j); y/=np.linalg.norm(y)
    return y,np.cross(v,y)

def dirs(n):
    i=np.arange(n)+.5; z=1-2*i/n; th=i*np.pi*(3-np.sqrt(5))
    return np.c_[np.sqrt(1-z*z)*np.cos(th), np.sqrt(1-z*z)*np.sin(th), z]

def ring(v,d,r,n=480):
    A,B=frame(v); t=np.arange(n)*2*np.pi/n
    return d*v+r*(np.cos(t)[:,None]*A+np.sin(t)[:,None]*B)

def make_points():
    sph=R*dirs(64000)
    rims=[ring(u,a,np.sqrt(R*R-a*a)) for u in U]
    pts=[sph[np.max(sph@U.T,axis=1)<a],*rims]
    for w in W:
        theta=R*R/q
        B=ring(w,theta,np.sqrt(R*R-theta**2),768)
        pts.append(B[np.max(B@U.T,axis=1)<a])
        for u in U:
            if abs(w@u)>1-1e-12: continue
            M=np.array([w,u]); v=M.T@np.linalg.solve(M@M.T,[theta,a])
            if v@v>R**2: continue
            e=np.cross(w,u);e/=np.linalg.norm(e)
            for p in [v+np.sqrt(R**2-v@v)*e,v-np.sqrt(R**2-v@v)*e]:
                if np.max(p@U.T)<a+1e-12: pts.append([p])
    # Exposed points on each envelope: support normal n=m w+sqrt(1-m²)e.
    # Parameterise the normal by angle to sample the circular meridian.
    sweep=[]
    for w in W:
        A,B=frame(w);j=np.arange(256)*2*np.pi/256
        e=np.cos(j)[:,None]*A+np.sin(j)[:,None]*B
        branch=[q*w[None,:]]
        for ang in np.linspace(np.arccos(c),np.arccos(np.sqrt((1+c)/2)),58)[:-1]:
            m=np.cos(ang)
            branch.append((m-c*q)*w+(np.sin(ang)-q*k)*e)
        # Sample the exact crease between the envelope and the connecting
        # hull. A common supporting normal satisfies h_E(n)=h_K(n).
        # For a single active truncation u the contact point of K is on
        # the circular rim; both endpoints of the common support segment
        # are included. This prevents angular stair-steps in the close-up.
        rimradius=np.sqrt(R**2-a**2)
        for u in U:
            z=u@w
            if abs(z)>1-1e-13:continue
            A=(u-z*w)/np.sqrt(1-z*z); B=np.cross(w,A)
            for angle in np.linspace(np.arccos(c),np.arccos(np.sqrt((1+c)/2)),700):
                m=np.cos(angle); sn=np.sin(angle)
                h=1-q*(c*m+k*sn)
                T=np.cos(np.arccos(a/R)-np.arccos(np.clip(h/R,-1,1)))
                co=(T-m*z)/(sn*np.sqrt(1-z*z))
                if abs(co)>1:continue
                for sign in [-1,1]:
                    e=co*A+sign*np.sqrt(1-co*co)*B
                    n=m*w+sn*e
                    pk=a*u+rimradius*(n-T*u)/np.sqrt(1-T*T)
                    pe=(m-c*q)*w+(sn-q*k)*e
                    pts.append(pk[None,:]); branch.append(pe[None,:])
        sweep.append(np.vstack(branch))
    K=np.vstack(pts)
    return K,rims,sweep

def clip(poly,u):
    v=poly@u-a; buf=[]
    for i in range(len(v)):
        j=(i+1)%len(v)
        if v[i]<=0: buf.append(poly[i])
        if (v[i]<0 and v[j]>0) or (v[i]>0 and v[j]<0):
            buf.append(poly[i]+(v[i]/(v[i]-v[j]))*(poly[j]-poly[i]))
    return np.array(buf)

def mesh(points,category,rims,with_clip=False):
    h=ConvexHull(points)
    tri=points[h.simplices]; normals=h.equations[:,:3].copy()
    lab=category[h.simplices]; kinds=np.full(len(tri),2)
    orig=np.all(lab==0,axis=1); kinds[orig]=0
    kinds[(np.all(lab==lab[:,:1],axis=1))&(lab[:,0]>=1)]=3
    # B_0 is dominated by K inside P; original planar K faces are separate.
    for u in U:
        ids=np.where(np.all(np.abs(normals-u)<1e-9,axis=1)&orig)[0]
        kinds[ids]=1
    if not with_clip:
        ids=kinds!=1
        return list(tri[ids])+rims,np.r_[normals[ids],U],np.r_[kinds[ids],np.ones(12,int)],rims
    # Evaluate clips only on triangles which cross an original cut, preserving
    # the facet's provenance through clipping. Fill all final cut polygons.
    violations=points@U.T-a
    worst=np.max(violations,axis=1)
    good=np.all(worst[h.simplices]<=1e-13,axis=1)
    candidates=np.flatnonzero(~good)
    polys=list(tri[good]); ns=list(normals[good]); ts=list(kinds[good]); cuts=[[] for _ in U]
    for row in candidates:
        ids=h.simplices[row]; poly=tri[row]
        vs=violations[ids]
        if np.any(np.min(vs,axis=0)>1e-13):continue
        for jj in np.flatnonzero(np.max(vs,axis=0)>1e-13):
            poly=clip(poly,U[jj])
            if len(poly)<3:break
        if len(poly)<3:continue
        polys.append(poly);ns.append(normals[row]);ts.append(kinds[row])
        for jj in np.flatnonzero(np.max(vs,axis=0)>-1e-11):
            v=poly[np.abs(poly@U[jj]-a)<1e-11]
            if len(v):cuts[jj].extend(v)
    for j,u in enumerate(U):
        A,B=frame(u);ps=np.vstack((rims[j],np.asarray(cuts[j]).reshape(-1,3)))
        order=ConvexHull(np.c_[ps@A,ps@B]).vertices
        face=ps[order];cuts[j]=face
        polys.append(face);ns.append(u);ts.append(1)
    return polys,np.array(ns),np.array(ts),cuts

def camera(az,el):
    az,el=np.deg2rad([az,el]);v=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    x=np.array([-np.sin(az),np.cos(az),0.]); y=np.cross(v,x); L=.75*v-.25*x+.62*y
    return v,np.c_[x,y],L/np.linalg.norm(L)

def prep(data,cam):
    ps,ns,typ,rims=data; v,P,L=cam
    ii=np.where(ns@v>2e-10)[0]
    ds=np.array([ps[i].mean(axis=0)@v for i in ii])
    ii=ii[np.argsort(ds)];n=ns[ii];t=typ[ii]
    colors=np.array([to_rgb(i) for i in COL])[t]
    gain=.64+.36*np.maximum(0,n@L)
    colors=colors*gain[:,None]
    p2=[ps[i]@P for i in ii]; r2=[r@P for r,u in zip(rims,U) if u@v>1e-10]
    bb=np.concatenate(p2)
    outline=bb[ConvexHull(bb).vertices]
    return p2,colors,r2,outline

def draw(ax,scene):
    polys,col,rims,cont=scene
    ax.add_collection(PolyCollection(polys,facecolors=col,edgecolors='none',antialiased=False,rasterized=True))
    for ring_ in rims:
        xy=np.vstack((ring_,ring_[0])); ax.plot(*xy.T,color='#776C55',lw=.36)
    xy=np.vstack((cont,cont[0]))
    ax.plot(*xy.T,color=INK,lw=.5)
    ax.set_aspect('equal'); ax.set_xlim(-.54,.54); ax.set_ylim(-.53,.53);ax.axis('off')

def legend(fig,labels):
    icons=[Line2D([],[],marker='s',ms=6.5,ls='',color=COL[i],mec='none') for i,_ in labels]
    fig.legend(icons,[v for _,v in labels],ncol=len(labels),loc='lower center',
               bbox_to_anchor=(.5,0),frameon=False,fontsize=8,
               handlelength=.8,handletextpad=.35,columnspacing=1.05)

def stamp(ax,text):
    ax.set_title(text,fontsize=10.5,pad=1)

def main():
    K,rims,sweeps=make_points()
    kg=np.zeros(len(K),int)
    H=np.vstack((K,q*W))
    allpts=np.vstack((K,(1-q)*dirs(27000),*sweeps))
    cat=np.concatenate([kg,np.full(27000,-2)]+[np.full(len(p),j+1) for j,p in enumerate(sweeps)])
    basic=mesh(K,kg,rims); simple=mesh(H,np.r_[kg,np.full(6,-1)],rims)
    enlarged=mesh(allpts,cat,rims,True)
    cam=camera(-52,24)
    a0,a1,a2=[prep(M,cam) for M in (basic,simple,enlarged)]
    fig=plt.figure(figsize=(6.55,3.18)); axes=[fig.add_axes([.025,.105,.465,.80]),fig.add_axes([.51,.105,.465,.80])]
    draw(axes[0],a0); draw(axes[1],a1)
    stamp(axes[0],r'(a) Truncated ball $K$');stamp(axes[1],r'(b) Six-apex hull $H$')
    for idx in (1,4):
        xy=q*W[idx]@cam[1]; axes[1].plot(*xy,'o',ms=2.7,mec='white',mew=.45,mfc='#86442E')
    legend(fig,[(0,'Original sphere'),(1,'Planar cut'),(2,'Added hull surface')])
    fig.savefig(OUT/'truncated_and_hull.pdf',dpi=365,facecolor='white');plt.close(fig)
    # Same orientation; inset enlarges precisely the indicated projected square.
    fig=plt.figure(figsize=(6.55,3.20)); axes=[fig.add_axes([.023,.127,.455,.765]),fig.add_axes([.538,.146,.43,.725])]
    draw(axes[0],a2);draw(axes[1],a2)
    centre=q*W[4]@cam[1]
    half=.105
    width=2*half
    for dim in (0,1):
        getattr(axes[1],('set_xlim','set_ylim')[dim])(centre[dim]-half,centre[dim]+half)
    box=Rectangle(centre-half,width,width,fill=False,ec='#263D47',ls=(0,(2.7,2)),lw=.71,zorder=10)
    axes[0].add_patch(box)
    for side in ('top','bottom','left','right'):
        axes[1].spines[side].set_visible(True)
    axes[1].add_patch(Rectangle(centre-half,width,width,fill=False,ec='#526973',lw=.8,clip_on=False))
    for ax in axes:
        ax.plot(*centre,'o',ms=3.3,mfc='#273D45',mec='white',mew=.55)
    stamp(axes[0],r'(a) Clipped swept body $F_*$');stamp(axes[1],r'(b) Neighbourhood of one apex')
    legend(fig,[(0,'Original sphere'),(1,'Planar cut'),(3,'Exposed sweep'),(2,'Connecting hull')])
    fig.savefig(OUT/'swept_patches.pdf',dpi=365,facecolor='white');plt.close(fig)
    print('Done:',OUT)
if __name__=='__main__':main()
