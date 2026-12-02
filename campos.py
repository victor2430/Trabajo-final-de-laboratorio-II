import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vega_sim as v
a,g=v.PAR["A"],v.PAR["G"]
d=np.load("salida/disenos.npz"); pi,po=d["p_init"],d["p_opt"]
Ri=v.evaluate(pi,0.005,a,g); Ro=v.evaluate(po,0.005,a,g)
X0,X1,Z0,Z1=v.PAR["OMEGA"]
xs=np.linspace(-0.3,0.3,25); zs=np.linspace(0.32,0.78,19); XX,ZZ=np.meshgrid(xs,zs)
def Eg(R): return v.bilin(R["ex"],R["xs"],R["zs"],XX,ZZ), v.bilin(R["ez"],R["xs"],R["zs"],XX,ZZ)
tgt=v.e_obj(XX,ZZ,a,g)
fig,ax=plt.subplots(1,3,figsize=(15,5.8),sharey=True)
for A,(nm,E) in zip(ax,[("Objetivo",tgt),("Inicial",Eg(Ri)),("Optimizado",Eg(Ro))]):
    m=np.hypot(*E); A.quiver(XX,ZZ,E[0],E[1],m,cmap="viridis",scale=60,width=.004)
    A.add_patch(plt.Rectangle((X0,Z0),X1-X0,Z1-Z0,fill=False,ec="r",lw=1.5))
    A.set_title(nm); A.set_xlabel("xi"); A.set_aspect("equal")
ax[0].set_ylabel("zeta"); fig.suptitle("Campo e = -grad u (flechas; color = módulo)")
fig.tight_layout(); fig.savefig("salida/fig5_campo_vectorial.png",dpi=130); plt.close(fig)

z=np.linspace(Z0,Z1,60); x=np.linspace(X0,X1,60)
fig,ax=plt.subplots(1,2,figsize=(11,4))
for nm,R in [("Inicial",Ri),("Optimizado",Ro)]:
    ax[0].plot(z,-v.bilin(R["ez"],R["xs"],R["zs"],0*z,z),label=nm)
    ax[1].plot(x,v.bilin(R["ex"],R["xs"],R["zs"],x,0*x+0.55),label=nm)
ax[0].plot(z,a+g*z,"k--",label="objetivo"); ax[1].plot(x,g*x,"k--",label="objetivo")
ax[0].set_xlabel("zeta (en xi=0)"); ax[0].set_ylabel("-e_zeta  (=a+g zeta)"); ax[0].legend()
ax[1].set_xlabel("xi (en zeta=0.55)"); ax[1].set_ylabel("e_xi  (=g xi)"); ax[1].legend()
fig.tight_layout(); fig.savefig("salida/fig6_perfiles_campo.png",dpi=130); plt.close(fig)

for nm,R in [("inicial",Ri),("opt",Ro)]:
    ez=-v.bilin(R["ez"],R["xs"],R["zs"],0*z,z)
    exx=v.bilin(R["ex"],R["xs"],R["zs"],x,0*x+0.55)
    slope=np.polyfit(x,exx,1)[0]
    print(nm,"-ez en eje: min %.2f max %.2f  media %.2f | pendiente d ez/dz (g_ef) %.2f | pendiente e_xi/xi %.2f"%(ez.min(),ez.max(),ez.mean(),np.polyfit(z,ez,1)[0],slope))
print("objetivo: -ez de %.2f a %.2f ; pendiente exi %.2f"%(a+g*Z0,a+g*Z1,g))
