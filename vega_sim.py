"""
Laboratorio II 2026 - Vega: campo de aceleracion y enfoque plano.
Todo en variables normalizadas: xi=x/l, zeta=z/l, u=phi/V0, e=-grad u.
Ecuacion de movimiento del electron normalizada: rho'' = grad u = -e.
Uso:  python vega_sim.py            (genera figuras y tablas en ./salida)
"""
import os, json, time, csv
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "salida")
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# PARAMETROS (todos los "dados" estan aca; documentarlos en el informe)
# ----------------------------------------------------------------------------
PAR = dict(
    ELL=0.10,            # m, longitud de normalizacion (dato elegido)
    V0=10.0,             # V, tension de normalizacion (dato elegido)
    XMAX=0.8, ZMAX=1.2,  # hoja: xi in [-XMAX,XMAX], zeta in [0,ZMAX]
    T=0.03,              # espesor (ancho real) de los trazos
    LEVELS=[0.0, 0.5, 1.0],        # potenciales de los 3 electrodos (en V0)
    A=1.5, G=0.8,        # objetivo: u = a*zeta + g/2 (zeta^2 - xi^2)
    OMEGA=(-0.12, 0.12, 0.40, 0.70),   # region de control (xmin,xmax,zmin,zmax)
    HMIN=0.18, HMAX=0.60,          # semi-apertura de cada electrodo
    ZB=[(0.08, 0.30), (0.35, 0.75), (0.75, 1.00)],   # limites de la posicion axial
    GAPZ=0.12,           # separacion axial minima entre trazos
    H_OPT_COARSE=0.02, H_OPT_FINE=0.01,   # pasos de malla del ajuste
    ZEXIT=1.10, ZIN=0.35,                 # planos de salida y entrada del haz
    V_IN=0.8,            # |v| de entrada (K0 = v^2/2 en unidades de q V0)
)
# parametros geometricos p = [h1,h2,h3, z1,z2,z3]   (6 parametros)
STARTS = {
    "S1": np.array([0.40, 0.40, 0.40, 0.20, 0.50, 0.85]),
    "S2": np.array([0.30, 0.50, 0.30, 0.15, 0.55, 0.95]),
    "S3": np.array([0.55, 0.25, 0.45, 0.28, 0.40, 0.80]),
}

# ----------------------------------------------------------------------------
# SOLVER DE LAPLACE  (diferencias finitas 5 puntos; Neumann con nodo fantasma)
# ----------------------------------------------------------------------------
def grid(h):
    nx = int(round(2 * PAR["XMAX"] / h)) + 1
    nz = int(round(PAR["ZMAX"] / h)) + 1
    return np.linspace(-PAR["XMAX"], PAR["XMAX"], nx), np.linspace(0, PAR["ZMAX"], nz)

def _lap1d(n):
    d = -2 * np.ones(n); up = np.ones(n - 1); lo = np.ones(n - 1)
    up[0] = 2; lo[-1] = 2          # espejo: flujo normal nulo en los extremos
    return sp.diags([lo, d, up], [-1, 0, 1], format="csr")

def solve_laplace(xs, zs, mask, val):
    """Laplace con Dirichlet en nodos mask (valor val), Neumann nulo en el resto
    del borde. Devuelve u[j,i] (j: zeta, i: xi). Solver directo (LU disperso):
    el error iterativo es de redondeo (~1e-13)."""
    nx, nz = len(xs), len(zs); hx = xs[1] - xs[0]; hz = zs[1] - zs[0]
    A = (sp.kron(sp.eye(nz), _lap1d(nx) / hx**2) +
         sp.kron(_lap1d(nz) / hz**2, sp.eye(nx))).tocsr()
    m = mask.ravel(); f = ~m
    u = np.zeros(nx * nz); u[m] = val.ravel()[m]
    rhs = -(A[f][:, m] @ u[m])
    u[f] = spla.spsolve(A[f][:, f].tocsc(), rhs)
    return u.reshape(nz, nx)

def field(u, xs, zs):
    ex = -np.gradient(u, xs[1] - xs[0], axis=1, edge_order=2)
    ez = -np.gradient(u, zs[1] - zs[0], axis=0, edge_order=2)
    return ex, ez

def bilin(F, xs, zs, x, z):
    hx = xs[1] - xs[0]; hz = zs[1] - zs[0]
    fx = (x - xs[0]) / hx; fz = (z - zs[0]) / hz
    i = np.clip(np.floor(fx).astype(int), 0, len(xs) - 2)
    j = np.clip(np.floor(fz).astype(int), 0, len(zs) - 2)
    tx = fx - i; tz = fz - j
    return (F[j, i] * (1 - tx) * (1 - tz) + F[j, i + 1] * tx * (1 - tz) +
            F[j + 1, i] * (1 - tx) * tz + F[j + 1, i + 1] * tx * tz)

# ----------------------------------------------------------------------------
# OBJETIVO ANALITICO
# ----------------------------------------------------------------------------
def u_obj(x, z, a, g): return a * z + 0.5 * g * (z**2 - x**2)
def e_obj(x, z, a, g): return g * x, -(a + g * z)

def check_laplace_sym():
    try:
        import sympy as s
        x, z, a, g = s.symbols("x z a g")
        u = a * z + g / 2 * (z**2 - x**2)
        return str(s.simplify(s.diff(u, x, 2) + s.diff(u, z, 2)))
    except Exception:
        return "0 (g - g, a mano)"

# ----------------------------------------------------------------------------
# VERIFICACION DEL SOLVER
# ----------------------------------------------------------------------------
def border_mask(nz, nx):
    m = np.zeros((nz, nx), bool); m[0, :] = m[-1, :] = True; m[:, 0] = m[:, -1] = True
    return m

def verify_solver():
    res = {"cuadratico": [], "exp_sin": []}
    for h in [0.1, 0.05, 0.025, 0.0125]:
        xs, zs = grid(h); X, Z = np.meshgrid(xs, zs); m = border_mask(len(zs), len(xs))
        for name, f in [("cuadratico", lambda X, Z: u_obj(X, Z, PAR["A"], PAR["G"])),
                        ("exp_sin", lambda X, Z: np.exp(X) * np.sin(Z))]:
            ue = f(X, Z); u = solve_laplace(xs, zs, m, ue)
            res[name].append((h, float(np.max(np.abs(u - ue)))))
    return res

# ----------------------------------------------------------------------------
# GEOMETRIA: 3 pares de placas espejo con apertura central libre
# ----------------------------------------------------------------------------
def electrodes(p, xs, zs):
    X, Z = np.meshgrid(xs, zs)
    mask = np.zeros(X.shape, bool); val = np.zeros(X.shape)
    for k in range(3):
        m = (np.abs(X) >= p[k] - 1e-12) & (np.abs(Z - p[3 + k]) <= PAR["T"] / 2 + 1e-12)
        mask |= m; val[m] = PAR["LEVELS"][k]
    return mask, val

def violation(p):
    v = 0.0
    for k in range(3):
        v += max(0, PAR["HMIN"] - p[k]) + max(0, p[k] - PAR["HMAX"])
        lo, hi = PAR["ZB"][k]
        v += max(0, lo - p[3 + k]) + max(0, p[3 + k] - hi)
    for k in range(2):
        v += max(0, PAR["GAPZ"] - (p[4 + k] - p[3 + k]))
    return v

X0, X1, Z0, Z1 = PAR["OMEGA"]
def sample_pts(n=13):
    xx, zz = np.meshgrid(np.linspace(X0, X1, n), np.linspace(Z0, Z1, n))
    return xx.ravel(), zz.ravel()

def evaluate(p, h, a, g):
    xs, zs = grid(h); mask, val = electrodes(p, xs, zs)
    u = solve_laplace(xs, zs, mask, val); ex, ez = field(u, xs, zs)
    px, pz = sample_pts()
    e1 = bilin(ex, xs, zs, px, pz); e2 = bilin(ez, xs, zs, px, pz)
    o1, o2 = e_obj(px, pz, a, g)
    d2 = (e1 - o1)**2 + (e2 - o2)**2
    ang = np.degrees(np.abs(np.arctan2(e1 * o2 - e2 * o1, e1 * o1 + e2 * o2)))
    return dict(xs=xs, zs=zs, mask=mask, val=val, u=u, ex=ex, ez=ez,
                J=float(d2.mean()), rms=float(np.sqrt(d2.mean())),
                emax=float(np.sqrt(d2.max())), ang_mean=float(ang.mean()),
                ang_max=float(ang.max()), eobj_rms=float(np.sqrt((o1**2 + o2**2).mean())))

def optimize(p0, a, g, label, log):
    hist = []
    def Jf(p):
        v = violation(p)
        if v > 0: return 1e2 * (1 + v)
        return evaluate(p, PAR["H_OPT_COARSE"], a, g)["J"]
    def Jfine(p):
        v = violation(p)
        if v > 0: return 1e2 * (1 + v)
        return evaluate(p, PAR["H_OPT_FINE"], a, g)["J"]
    for stage, f, nf in [("grueso", Jf, 500), ("fino", Jfine, 160)]:
        best = [np.inf]
        def wrapped(p, f=f, stage=stage, best=best):
            j = f(p); best[0] = min(best[0], j); hist.append((stage, best[0])); return j
        simplex = np.vstack([p0] + [p0 + 0.04 * np.eye(6)[i] for i in range(6)])
        r = minimize(wrapped, p0, method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, maxfev=nf, xatol=1e-3, fatol=1e-7))
        p0 = r.x
        log(f"  [{label}] etapa {stage}: J={r.fun:.5f}  nfev={r.nfev}")
    return p0, hist

# ----------------------------------------------------------------------------
# TRAYECTORIAS: rho'' = grad u = -e   (RK4 vectorizado, mismo conjunto de particulas)
# ----------------------------------------------------------------------------
def make_particles():
    nxi, nth = 21, 9
    x0 = np.linspace(-0.08, 0.08, nxi); th = np.radians(np.linspace(-4, 4, nth))
    XX, TT = np.meshgrid(x0, th)
    x = XX.ravel(); t = TT.ravel(); v = PAR["V_IN"]
    return x, np.full_like(x, PAR["ZIN"]), v * np.sin(t), v * np.cos(t)

def field_analytic(a, g):
    return (lambda x, z: (g * x, -(a + g * z)), lambda x, z: u_obj(x, z, a, g), None)

def field_grid(R):
    xs, zs = R["xs"], R["zs"]
    def ef(x, z): return bilin(R["ex"], xs, zs, x, z), bilin(R["ez"], xs, zs, x, z)
    def uf(x, z): return bilin(R["u"], xs, zs, x, z)
    def coll(x, z):
        i = np.clip(np.rint((x - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
        j = np.clip(np.rint((z - zs[0]) / (zs[1] - zs[0])).astype(int), 0, len(zs) - 1)
        out = (np.abs(x) > PAR["XMAX"]) | (z < 0) | (z > PAR["ZMAX"])
        return R["mask"][j, i] | out
    return ef, uf, coll

def trace(fld, dt, nmax=20000):
    ef, uf, coll = fld
    x, z, vx, vz = make_particles(); n = len(x)
    status = np.zeros(n, int)          # 0 vivo, 1 llego a la salida, 2 perdido
    ex_out = np.full((n, 3), np.nan)    # xi, vxi, vzeta en el plano de salida
    H0 = 0.5 * (vx**2 + vz**2) - uf(x, z); dH = np.zeros(n)
    tr = [np.c_[x, z]]
    def acc(x, z):
        e1, e2 = ef(x, z); return -e1, -e2
    for step in range(nmax):
        al = status == 0
        if not al.any(): break
        X, Z, VX, VZ = x[al], z[al], vx[al], vz[al]
        k1x, k1z = VX, VZ; a1x, a1z = acc(X, Z)
        k2x, k2z = VX + .5 * dt * a1x, VZ + .5 * dt * a1z; a2x, a2z = acc(X + .5 * dt * k1x, Z + .5 * dt * k1z)
        k3x, k3z = VX + .5 * dt * a2x, VZ + .5 * dt * a2z; a3x, a3z = acc(X + .5 * dt * k2x, Z + .5 * dt * k2z)
        k4x, k4z = VX + dt * a3x, VZ + dt * a3z; a4x, a4z = acc(X + dt * k3x, Z + dt * k3z)
        Xn = X + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); Zn = Z + dt / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        VXn = VX + dt / 6 * (a1x + 2 * a2x + 2 * a3x + a4x); VZn = VZ + dt / 6 * (a1z + 2 * a2z + 2 * a3z + a4z)
        idx = np.where(al)[0]
        # llegada al plano de salida (interpolacion lineal)
        arr = Zn >= PAR["ZEXIT"]
        if arr.any():
            s = (PAR["ZEXIT"] - Z[arr]) / (Zn[arr] - Z[arr])
            ex_out[idx[arr]] = np.c_[X[arr] + s * (Xn[arr] - X[arr]),
                                     VX[arr] + s * (VXn[arr] - VX[arr]),
                                     VZ[arr] + s * (VZn[arr] - VZ[arr])]
            status[idx[arr]] = 1
        if coll is not None:
            hit = coll(Xn, Zn) & ~arr
            status[idx[hit]] = 2
        back = (Zn < 0.2) & ~arr; status[idx[back]] = 2
        x[idx], z[idx], vx[idx], vz[idx] = Xn, Zn, VXn, VZn
        ok = (status[idx] == 0)
        Hn = 0.5 * (VXn**2 + VZn**2) - uf(Xn, Zn)
        dH[idx[ok]] = np.maximum(dH[idx[ok]], np.abs(Hn[ok] - H0[idx[ok]]))
        if step % 20 == 0: tr.append(np.c_[x.copy(), z.copy()])
    status[status == 0] = 2
    return dict(status=status, out=ex_out, dH=dH, H0=H0, traj=np.array(tr))

def beam_metrics(T):
    ok = T["status"] == 1; o = T["out"][ok]
    th = np.degrees(np.arctan2(o[:, 1], o[:, 2]))
    x0, _, vx0, vz0 = make_particles()
    th0 = np.degrees(np.arctan2(vx0, vz0))
    return dict(transmision=float(ok.mean()), ancho_rms=float(np.std(o[:, 0])) if ok.any() else np.nan,
                div_rms_deg=float(np.sqrt(np.mean(th**2))) if ok.any() else np.nan,
                div_media_abs_deg=float(np.mean(np.abs(th))) if ok.any() else np.nan,
                ancho0_rms=float(np.std(x0)), div0_rms_deg=float(np.sqrt(np.mean(th0**2))),
                dH_max=float(T["dH"][ok].max()) if ok.any() else np.nan)

def verify_integrator(a, g):
    """Trayectoria unica en el campo objetivo (solucion exacta conocida)."""
    w = np.sqrt(g); x0, z0, vx0, vz0, tf = 0.05, 0.4, 0.1, 0.7, 1.0
    ex = lambda t: (x0 * np.cos(w * t) + vx0 / w * np.sin(w * t),
                    -a / g + (z0 + a / g) * np.cosh(w * t) + vz0 / w * np.sinh(w * t))
    out = []
    for dt in [0.04, 0.02, 0.01, 0.005]:
        s = np.array([x0, z0, vx0, vz0]); n = int(round(tf / dt))
        f = lambda s: np.array([s[2], s[3], -g * s[0], a + g * s[1]])
        for _ in range(n):
            k1 = f(s); k2 = f(s + .5 * dt * k1); k3 = f(s + .5 * dt * k2); k4 = f(s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xe, ze = ex(tf)
        out.append((dt, float(np.hypot(s[0] - xe, s[1] - ze))))
    return out

# ----------------------------------------------------------------------------
# PLAN DE MEDICION (con cruces de puntos vecinos)
# ----------------------------------------------------------------------------
def plan_medicion(designs, h=0.005, delta=0.05):
    rows = []; trunc = {}
    for name, p in designs.items():
        R = evaluate(p, h, PAR["A"], PAR["G"]); xs, zs = R["xs"], R["zs"]
        pts = [(x, z, "Omega") for x in np.linspace(-0.09, 0.09, 4) for z in np.linspace(0.43, 0.67, 4)]
        pts += [(-0.30, 0.2, "fuera"), (0.30, 0.2, "fuera"), (-0.30, 0.55, "fuera"),
                (0.30, 0.55, "fuera"), (0.0, 0.2, "fuera"), (0.0, 0.9, "fuera")]
        err = []
        for k, (x, z, reg) in enumerate(pts):
            for tag, dx, dz in [("c", 0, 0), ("E", delta, 0), ("O", -delta, 0), ("N", 0, delta), ("S", 0, -delta)]:
                rows.append([name, k, tag, round(x + dx, 4), round(z + dz, 4), reg,
                             round(float(bilin(R["u"], xs, zs, x + dx, z + dz)), 6),
                             round(x * PAR["ELL"] * 100 + dx * PAR["ELL"] * 100, 3),
                             round((z + dz) * PAR["ELL"] * 100, 3)])
            u = lambda dx, dz: bilin(R["u"], xs, zs, x + dx, z + dz)
            eest = (-(u(delta, 0) - u(-delta, 0)) / (2 * delta), -(u(0, delta) - u(0, -delta)) / (2 * delta))
            eref = (float(bilin(R["ex"], xs, zs, x, z)), float(bilin(R["ez"], xs, zs, x, z)))
            err.append(np.hypot(eest[0] - eref[0], eest[1] - eref[1]))
        trunc[name] = float(np.sqrt(np.mean(np.square(err))))
    with open(os.path.join(OUT, "plan_medicion.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["diseno", "punto", "rol", "xi", "zeta", "region", "u_sim", "x_cm", "z_cm"])
        w.writerows(rows)
    return trunc

# ----------------------------------------------------------------------------
# FIGURAS
# ----------------------------------------------------------------------------
def draw_design(ax, R, title, a, g, show_err=True):
    xs, zs = R["xs"], R["zs"]; u = np.ma.array(R["u"], mask=R["mask"])
    cs = ax.contourf(xs, zs, u, 30, cmap="viridis")
    ax.contour(xs, zs, u, 15, colors="w", linewidths=.4)
    ax.imshow(np.ma.array(np.ones_like(R["u"]), mask=~R["mask"]), extent=[xs[0], xs[-1], zs[0], zs[-1]],
              origin="lower", cmap="gray_r", vmin=0, vmax=1.6, aspect="auto")
    ax.add_patch(plt.Rectangle((X0, Z0), X1 - X0, Z1 - Z0, fill=False, ec="r", lw=1.5))
    ax.set_title(f"{title}\nRMS={R['rms']:.3f}", fontsize=9); ax.set_xlabel("xi"); ax.set_ylabel("zeta")
    ax.set_aspect("equal")

def error_map(ax, R, a, g, vmax):
    xs, zs = R["xs"], R["zs"]; X, Z = np.meshgrid(xs, zs)
    o1, o2 = e_obj(X, Z, a, g); err = np.hypot(R["ex"] - o1, R["ez"] - o2)
    sel = (X >= X0 - .05) & (X <= X1 + .05) & (Z >= Z0 - .05) & (Z <= Z1 + .05) & ~R["mask"]
    E = np.ma.array(err, mask=~sel); im = ax.pcolormesh(xs, zs, E, vmin=0, vmax=vmax, shading="auto")
    ax.add_patch(plt.Rectangle((X0, Z0), X1 - X0, Z1 - Z0, fill=False, ec="r", lw=1.5))
    ax.set_xlim(-.3, .3); ax.set_ylim(.3, .8); ax.set_aspect("equal"); return im

# ----------------------------------------------------------------------------
def main():
    t0 = time.time(); logf = open(os.path.join(OUT, "log.txt"), "w")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    a, g = PAR["A"], PAR["G"]; summary = {}
    log(f"Laplace(u_obj) = {check_laplace_sym()}")

    # 1) Verificacion del solver
    ver = verify_solver(); summary["verificacion_solver"] = ver
    log("Verificacion del solver (error max vs exacta):")
    for k, v in ver.items():
        ords = [np.log2(v[i][1] / v[i + 1][1]) for i in range(len(v) - 1) if v[i + 1][1] > 1e-11]
        log(f"  {k}: " + ", ".join(f"h={h}: {e:.2e}" for h, e in v) + f"  orden~{np.round(ords, 2)}")

    # 2) Ajuste inverso desde 3 puntos iniciales
    results = {}; hists = {}
    for lab, p0 in STARTS.items():
        log(f"Ajuste desde {lab}: p0={p0}")
        p, hist = optimize(p0, a, g, lab, log); results[lab] = p; hists[lab] = hist
    # reevaluacion en malla fina (h=0.005) de inicio y optimo de cada arranque
    table = {}
    for lab in STARTS:
        Ri = evaluate(STARTS[lab], 0.005, a, g); Ro = evaluate(results[lab], 0.005, a, g)
        table[lab] = dict(p0=STARTS[lab].tolist(), popt=results[lab].tolist(),
                          J_inicial=Ri["J"], J_opt=Ro["J"], rms_inicial=Ri["rms"], rms_opt=Ro["rms"],
                          emax_opt=Ro["emax"], ang_media_opt=Ro["ang_mean"], ang_max_opt=Ro["ang_max"],
                          eobj_rms=Ro["eobj_rms"])
        log(f"  {lab}: RMS ini={Ri['rms']:.3f} -> opt={Ro['rms']:.3f} (malla fina h=0.005), "
            f"emax={Ro['emax']:.3f}, ang medio={Ro['ang_mean']:.2f} deg")
    summary["ajuste"] = table
    best = min(table, key=lambda k: table[k]["J_opt"]); log(f"Mejor: {best}")
    p_init = STARTS[best]; p_opt = results[best]

    # control g=0: diseno optimizado para aceleracion pura
    log("Ajuste de control g=0 (solo aceleracion)")
    p_g0, _ = optimize(p_opt, a, 0.0, "g0", log)

    # 3) Refinamiento de malla del diseno optimo
    ref = []
    for h in [0.02, 0.01, 0.005]:
        R = evaluate(p_opt, h, a, g); ref.append((h, R["rms"], R["emax"]))
        log(f"  refinamiento h={h}: RMS={R['rms']:.4f}  emax={R['emax']:.4f}")
    summary["refinamiento_malla"] = ref
    # sensibilidad a la rasterizacion: pequenios corrimientos sub-celda
    ras = [evaluate(p_opt + np.r_[0, 0, 0, d, d, d], 0.01, a, g)["rms"] for d in np.linspace(0, 0.01, 6)]
    summary["rasterizacion_rms_vs_corrimiento"] = ras
    log("  salto por rasterizacion (RMS al desplazar z 0..0.01 en pasos de 0.002, h=0.01): " +
        ", ".join(f"{r:.4f}" for r in ras))

    # 4) Integrador
    vi = verify_integrator(a, g); summary["integrador_vs_exacta"] = vi
    ords = [np.log2(vi[i][1] / vi[i + 1][1]) for i in range(len(vi) - 1)]
    log("Integrador RK4 vs solucion exacta: " + ", ".join(f"dt={d}: {e:.2e}" for d, e in vi) + f" orden~{np.round(ords, 2)}")

    # 5) Haces
    Rinit = evaluate(p_init, 0.005, a, g); Ropt = evaluate(p_opt, 0.005, a, g); Rg0 = evaluate(p_g0, 0.005, a, g)
    cases = {"Objetivo ideal (g=0.8)": field_analytic(a, g),
             "Ideal solo aceleracion (g=0)": field_analytic(a, 0.0),
             "Diseno inicial": field_grid(Rinit), "Diseno optimizado (g)": field_grid(Ropt),
             "Diseno control optimizado g=0": field_grid(Rg0)}
    traj = {}; beams = {}
    for k, f in cases.items():
        traj[k] = trace(f, 0.002); beams[k] = beam_metrics(traj[k])
        m = beams[k]
        log(f"  {k:32s} transm={m['transmision']:.2f}  ancho_rms={m['ancho_rms']:.4f} (entrada {m['ancho0_rms']:.4f})  "
            f"div_rms={m['div_rms_deg']:.2f} deg (entrada {m['div0_rms_deg']:.2f})  dH_max={m['dH_max']:.1e}")
    summary["haces"] = beams
    conv = []
    for dt in [0.004, 0.002, 0.001]:
        m = beam_metrics(trace(field_grid(Ropt), dt)); conv.append((dt, m["div_rms_deg"], m["ancho_rms"], m["transmision"], m["dH_max"]))
        log(f"  convergencia dt={dt}: div_rms={m['div_rms_deg']:.4f} ancho={m['ancho_rms']:.5f} T={m['transmision']:.3f} dH={m['dH_max']:.1e}")
    summary["convergencia_dt"] = conv

    # 6) Plan de medicion
    tr = plan_medicion({"inicial": p_init, "optimizado": p_opt})
    summary["error_truncamiento_E_cruz_delta0.05"] = tr
    log(f"Plan de medicion escrito. Error de truncamiento del campo por cruz (delta=0.05): {tr}")
    sigV = 0.01 / PAR["V0"]; log(f"Ruido en e por cruz con sigma_V=0.01 V, delta=0.05: {sigV / (np.sqrt(2) * 0.05):.4f} (unidades e)")

    # ---------------- figuras ----------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, v in ver.items(): ax[0].loglog([h for h, _ in v], [max(e, 1e-16) for _, e in v], "o-", label=k)
    hh = np.array([0.0125, 0.1]); ax[0].loglog(hh, 0.02 * hh**2, "k--", label="pendiente 2")
    ax[0].set_xlabel("h"); ax[0].set_ylabel("error max"); ax[0].legend(); ax[0].set_title("Verificacion del solver")
    ax[1].loglog([d for d, _ in vi], [e for _, e in vi], "o-"); ax[1].loglog([.005, .04], [3e-9, 3e-9 * 8**4], "k--", label="pendiente 4")
    ax[1].set_xlabel("dt"); ax[1].set_ylabel("error posicion"); ax[1].legend(); ax[1].set_title("RK4 vs exacta")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_verificacion.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(13, 9))
    for c, (nm, R, p) in enumerate([("Inicial", Rinit, p_init), ("Optimizado", Ropt, p_opt), ("Control g=0", Rg0, p_g0)]):
        draw_design(ax[0, c], R, nm, a, g)
    vmax = 1.0
    for c, (nm, R) in enumerate([("Inicial", Rinit), ("Optimizado", Ropt), ("Control g=0", Rg0)]):
        im = error_map(ax[1, c], R, a, g, vmax); ax[1, c].set_title(f"|e - e_obj|  {nm}", fontsize=9)
    fig.colorbar(im, ax=ax[1, :], shrink=.7); fig.savefig(os.path.join(OUT, "fig2_disenos_y_error.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for lab, hst in hists.items(): ax.semilogy([h[1] for h in hst], label=lab)
    ax.set_xlabel("evaluaciones (grueso luego fino)"); ax.set_ylabel("mejor J"); ax.legend(); ax.set_title("Evolucion de la funcion objetivo")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_ajuste.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 5, figsize=(17, 7))
    for c, (k, T) in enumerate(traj.items()):
        tj = T["traj"]
        for i in range(tj.shape[1]): ax[0, c].plot(tj[:, i, 0], tj[:, i, 1], lw=.4, color="C0" if T["status"][i] == 1 else "C3")
        ax[0, c].axhline(PAR["ZEXIT"], color="k", ls="--", lw=.6); ax[0, c].set_xlim(-.8, .8); ax[0, c].set_ylim(.3, 1.2)
        ax[0, c].set_title(k, fontsize=8); ax[0, c].set_xlabel("xi")
        ok = T["status"] == 1; o = T["out"][ok]
        ax[1, c].plot(o[:, 0], np.degrees(np.arctan2(o[:, 1], o[:, 2])), ".", ms=3)
        x0, _, vx0, vz0 = make_particles(); ax[1, c].plot(x0, np.degrees(np.arctan2(vx0, vz0)), ".", ms=1, color="gray")
        ax[1, c].set_xlabel("xi (salida)"); ax[1, c].set_ylabel("angulo [deg]"); ax[1, c].set_xlim(-.3, .3); ax[1, c].set_ylim(-8, 8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_trayectorias_fase.png"), dpi=130); plt.close(fig)

    json.dump(summary, open(os.path.join(OUT, "resultados.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    np.savez(os.path.join(OUT, "disenos.npz"), p_init=p_init, p_opt=p_opt, p_g0=p_g0)
    log(f"Listo en {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
