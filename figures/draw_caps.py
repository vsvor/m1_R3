#!/usr/bin/env python3
"""Two counted portions of a fixed auxiliary ball (one of six)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon
from pathlib import Path
from draw_bodies import W,U,q,a,R,c,k,frame,INK
O=Path(__file__).resolve().parent
t=9/25; r=1-np.sqrt(q*q+t*t+2*c*q*t)
w=W[0]; v1,v2=U[np.isclose(U@w,c)]
b=np.sqrt(R*R-a*a); A=a-q*c; B=q*k-b; d=np.hypot(A,B)
nn=[(B*v+A*(w-c*v)/k)/d for v in (v1,v2)]
C=w@nn[0]; delta=r-(q-t)*C; l=np.sqrt(2*r*delta-delta**2)
view=nn[0]+nn[1]; view/=np.linalg.norm(view)
right=nn[1]-nn[0];right/=np.linalg.norm(right)
vert=np.cross(view,right); proj=np.c_[right,vert]
fig=plt.figure(figsize=(6.55,2.55))
ax=fig.add_axes([.015,.04,.45,.82]); bx=fig.add_axes([.57,.26,.375,.52])
ax.set_title('(a) One fixed auxiliary ball',fontsize=10.5,pad=0)
fig.text(.76,.925,'(b) Meridian of one counted cap',ha='center',fontsize=10.5)
# Orthographic rendering in radius units, looking along the bisector of n1,n2.
u=np.linspace(-1,1,430); x,y=np.meshgrid(u,u); z=np.sqrt(np.maximum(0,1-x*x-y*y))
gain=.74+.245*np.maximum(0,-.4*x+.62*y+.67*z)
rgba=np.ones((*x.shape,4))
rgba[:,:,:3]=gain[:,:,None]*np.array(to_rgb('#AFD3DB'))
rgba[:,:,3]=x*x+y*y<=1
ax.imshow(rgba,extent=(-1,1,-1,1),origin='lower',interpolation='bilinear')
ang=np.linspace(0,2*np.pi,400)
ax.plot(np.cos(ang),np.sin(ang),color=INK,lw=.6)
for j,n in enumerate(nn):
    ey,ez=frame(n)
    zone=((r-delta)*n+l*(np.cos(ang)[:,None]*ey+np.sin(ang)[:,None]*ez))@proj/r
    ax.add_patch(Polygon(zone,closed=True,lw=.55,facecolor='#3F937A',edgecolor='#285D52',zorder=3))
    point=(1.0-delta/r)*n@proj
    ax.annotate('$S_{w,v_%d}$'%(j+1),xy=point+[0,.1],xytext=((j-.5)*1.08,.89),
                ha='center',va='bottom',fontsize=9.8,
                arrowprops=dict(arrowstyle='-',color=INK,lw=.55))
ax.set_xlim(-1.14,1.14);ax.set_ylim(-1.08,1.15);ax.set_aspect('equal');ax.axis('off')
# The solid cap in a meridian, in normalized chord and normal coordinates.
X=np.linspace(-1,1,701)
Y=(1-X*X)*(2*r-delta)/(np.sqrt(r*r-l*l*X*X)+(r-delta))
bx.fill_between(X,0,Y,color='#A1CABC',edgecolor='none')
bx.plot(X,Y,color='#307B64',lw=1.3)
bx.axhline(0,color=INK,lw=.8)
bx.text(0,.37,'counted volume\nin section',ha='center',va='center',fontsize=8,color='#2D6252')
bx.set(xlim=(-1.1,1.1),ylim=(-.06,1.08),xticks=[-1,0,1],yticks=[0,1],
       xlabel='Tangential offset / chord half-width',ylabel='Height / cap height')
bx.yaxis.label.set_size(8.0);bx.xaxis.label.set_size(8.0)
bx.tick_params(labelsize=7.6,length=2.3,width=.5,pad=2)
for s in ('top','right','bottom'): bx.spines[s].set_visible(False)
bx.spines['left'].set_linewidth(.55)
fig.savefig(O/'fixed_caps.pdf',dpi=345,facecolor='white')
