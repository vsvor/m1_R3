"""Regenerate the optional diagnostic figure in METHOD.pdf with Matplotlib."""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

src = Path(__file__).parent
w = np.load(src/'example/fixed.npz')
x,y,z = w['points'].T/w['parameters'][1]
s3 = np.sqrt(3.)
# Projection onto the vertical mirror plane with horizontal azimuth pi/6.
# For a reflection-invariant convex set this is also the section.
u = np.r_[(3*x+y)/(2*s3),(-3*x+y)/(2*s3)]
p = np.column_stack([np.tile(u,2),np.r_[z,z,-z,-z]])
h = ConvexHull(p)
theta = np.linspace(0,np.pi,2001)
q = np.stack([np.cos(theta),np.sin(theta)])
r = np.zeros(len(theta))
for a,b in zip(range(0,len(theta),200),range(200,len(theta)+200,200)):
    e = h.equations
    r[a:b] = 1/np.max((e[:,:2]/(-e[:,2:]))@q[:,a:b],axis=0)
projection = np.maximum.reduce([s3/2*np.abs(q[0]), q[0]/s3+np.sqrt(2/3)*q[1],
                                 -q[0]/(2*s3)+np.sqrt(2/3)*q[1]])
core = np.minimum(.5,.4570911548/projection)
deg = np.degrees(theta)
delta = 1000*(r-core)
ink = '#18314a'
teal = '#06786e'
rust = '#bb4e2a'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'font.size':9,'pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(6.7,1.94))
ax.set_axisbelow(True)
ax.grid(axis='y',color='#e1e8ec',linewidth=.7)
ax.axhline(0,color=ink,lw=.7)
ax.fill_between(deg,0,np.maximum(delta,0),color=teal,alpha=.22)
ax.fill_between(deg,0,np.minimum(delta,0),color=rust,alpha=.22)
ax.plot(deg,np.where(delta>=-1e-4,delta,np.nan),color=teal,lw=1.6)
ax.plot(deg,np.where(delta<=1e-4,delta,np.nan),color=rust,lw=1.6)
ax.set_xlim(0,180)
ax.xaxis.set_major_locator(MultipleLocator(30))
ax.set_ylabel(r'$10^3 (r_{\rm new}-r_{\rm core})$')
ax.set_xlabel('Elevation along the upper half-section (degrees)')
ax.spines[['top','right','left']].set_visible(False)
ax.spines['bottom'].set_color('#bccbd0')
ax.tick_params(length=0,pad=4)
ax.text(.03,.88,'Inside the core',color=rust,transform=ax.transAxes,weight='bold',va='center')
ax.text(.97,.88,'Beyond the core',color=teal,transform=ax.transAxes,weight='bold',ha='right',va='center')
fig.tight_layout(pad=.3)
fig.savefig(src/'section.pdf')
print(delta.min(),delta.max())
