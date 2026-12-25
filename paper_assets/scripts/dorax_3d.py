import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as CM
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,
                     'pdf.fonttype':42,'svg.fonttype':'path'})
# geometry (edit here)
beta, kappa = 2.0, 0.12                  # failure boundary t = beta + kappa*u^2
xc = (3.8, 1.5)                          # off-axis proposal centre (t, u)
slices = [1.5, 0.5, -0.5, -1.5]          # back to front
g = lambda u: beta + kappa*u**2
dens = lambda t,u,mt=0,mu=0: np.exp(-((t-mt)**2+(u-mu)**2)/2)/(2*np.pi)
TL,TH,UL,UH,ZH = -3,6,-3,3,0.18
RED,BLUE,TEAL = '#B22222','#1F4FB4','#127A68'

def setup(ax,title):
    ax.set(xlim=(TL,TH),ylim=(UL,UH),zlim=(0,ZH))
    ax.set_box_aspect((1.35,1.0,0.68),zoom=0.98); ax.view_init(24,-58)
    ax.set_xticks(range(-2,7,2)); ax.set_yticks(range(-2,3,2)); ax.set_zticks([0,.05,.10,.15])
    for a in (ax.xaxis,ax.yaxis,ax.zaxis):
        a.pane.set_facecolor((1,1,1,0)); a.pane.set_edgecolor('#BBBBBB')
        a._axinfo['grid'].update(color='#D4D4D4',linewidth=.5)
        a._axinfo['tick'].update(inward_factor=0,outward_factor=.25)
    ax.tick_params(labelsize=7,pad=-3)
    ax.set_xlabel(r'Axial $t=a^{\mathsf{T}}x$',labelpad=-2)
    ax.set_ylabel(r'Orthogonal $u_\perp$',labelpad=-7)
    ax.zaxis.set_rotate_label(False); ax.set_zlabel('Density',rotation=90,labelpad=-5)
    ax.set_title(title,fontsize=8.5,fontweight='bold',y=.98)

def surface(ax,T,U,Z,cmap,alpha,z):
    s=ax.plot_surface(T,U,Z,cmap=cmap,alpha=alpha,linewidth=0,antialiased=True,
                      rcount=160,ccount=160,zorder=z,vmin=0,vmax=.16)
    s.set_rasterized(True)

def prior(ax,alpha):
    T,U=np.meshgrid(np.linspace(TL,3.2,200),np.linspace(UL,UH,200))
    T=np.where(T>g(U),g(U),T)
    surface(ax,T,U,dens(T,U),CM.from_list('b',['#EEF4FA','#AFCBE5','#4F7FB5']),alpha,1)

def boundary(ax):
    u=np.linspace(UL,UH,120)
    W=[[(g(a),a,0),(g(b),b,0),(g(b),b,.12),(g(a),a,.12)] for a,b in zip(u[:-1],u[1:])]
    c=Poly3DCollection(W,facecolors=(0.80,0.25,0.25,0.13),linewidths=0,zorder=4)
    c.set_rasterized(True); ax.add_collection3d(c)
    ax.plot(g(u),u,0*u,color=RED,lw=1.5,zorder=5)
    ax.plot(g(u),u,0*u+.12,color=RED,lw=.6,alpha=.6,zorder=5)

plt.close('all'); fig=plt.figure(figsize=(7.16,3.25))
a1=fig.add_axes([-.035,0,.50,.98],projection='3d',computed_zorder=False)
a2=fig.add_axes([.468,0,.50,.98],projection='3d',computed_zorder=False)

# (a) isotropic IS
setup(a1,'(a) Isotropic IS: Off-Axis Weight Collapse')
prior(a1,.62); boundary(a1)
r,th=np.meshgrid(np.linspace(0,2.6,90),np.linspace(0,2*np.pi,160))
T,U=xc[0]+r*np.cos(th), np.clip(xc[1]+r*np.sin(th),UL,UH)
surface(a1,T,U,dens(T,U,*xc),CM.from_list('r',['#F6D5D2','#D9776F','#8E1B1B']),.55,6)
k=np.linspace(0,2*np.pi,200)
for rr in (1.6,):
    a1.plot(xc[0]+rr*np.cos(k),xc[1]+rr*np.sin(k),0*k,'--',color=RED,lw=.8,zorder=8)
# 36 samples from q = N(x_c, I), thinned for legibility (min. spacing 0.32)
S=[]
for p in np.random.default_rng(3).normal(xc,1.0,(2000,2)):
    if np.linalg.norm(p-xc)<1.4 and all(np.linalg.norm(p-q)>0.32 for q in S): S.append(p)
    if len(S)==36: break
S=np.array(S)
a1.scatter(S[:,0],S[:,1],0*S[:,0],s=4,c=RED,alpha=.75,depthshade=False,linewidths=0,zorder=9)
a1.scatter([xc[0]],[xc[1]],[0],marker='x',s=26,c='#5A0A0A',linewidths=1.2,depthshade=False,zorder=10)
top=dens(*xc,*xc)
a1.plot([xc[0]]*2,[xc[1]]*2,[0,top],':',color=RED,lw=.9,zorder=9)
a1.text(3.5,1.5,.205,'Off-axis $x_c$\n'+r'$(\|x_\perp\|\approx\sqrt{d-1}\,)$',color=RED,ha='center',fontsize=8,zorder=20)

# (b) axial slices
setup(a2,'(b) DORAX (1D Axial): Orthogonal Weight ' r'$\equiv 1$')
prior(a2,.38)
def curve(u0,lo,hi,z):
    t=np.linspace(lo,hi,200); a2.plot(t,0*t+u0,dens(t,u0),color=BLUE,lw=1.25,zorder=z)
for u0 in slices: curve(u0,TL,g(u0),3)
boundary(a2)
for i,u0 in enumerate(slices):
    z=6+i; t=np.linspace(g(u0),TH,120); d=dens(t,u0)
    P=[(t[0],u0,0)]+[(x,u0,y) for x,y in zip(t,d)]+[(t[-1],u0,0)]
    a2.add_collection3d(Poly3DCollection([P],facecolors=(0.07,0.55,0.45,0.7),edgecolors=TEAL,linewidths=.7,zorder=z))
    curve(u0,g(u0),TH,z+.3)
    a2.scatter([g(u0)],[u0],[0],s=14,c=TEAL,edgecolors='white',linewidths=.5,depthshade=False,zorder=z+.5)
a2.text(4.3,0.3,.105,'1D Axial Slices\n'+r'$(w_\perp\equiv 1)$',color=TEAL,ha='center',fontsize=8,zorder=20)

for e in ('pdf','svg','png'):
    fig.savefig(f'/mnt/user-data/outputs/dorax_3d.{e}',dpi=600 if e!='png' else 300)
