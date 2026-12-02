"""
Analisis de las medidas experimentales (hoja resistiva) frente al modelo.
Lee datos/medidas.py (V en volts; columnas x=-1,0,+1 cm; 20 filas z=1..20 cm),
corre la simulacion de los dos disenos y escribe figuras + salida/numeros.tex.
Supuestos declarados (ver informe): z_i = i cm medido desde el borde inferior,
x medido desde el eje de simetria, l = 19 cm, niveles nominales 0, 6.69, 15.5 V.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "datos")); sys.path.insert(0, HERE)
from medidas import OPT, INI, arr
import vega_sim as v

OUT = os.path.join(HERE, "salida")
A_, G_ = v.PAR["A"], v.PAR["G"]
ELL = v.PAR["ELL"] * 100.0                # cm
V0N = v.PAR["V0"]                         # V (tension maxima aplicada)
LEV_DIS = [0.0, 0.5, 1.0]                 # niveles del diseno
LEV_REAL = [x / V0N for x in v.PAR["V_APLICADOS"]]   # niveles aplicados: 0, 6,69 y 15,5 V
XS = np.array([-1.0, 0.0, 1.0])
rng = np.random.default_rng(2026)
NB = 5000
d = np.load(os.path.join(OUT, "disenos.npz"))
P = {"OPT": d["p_opt"], "INI": d["p_init"]}
v.PAR["LEVELS"] = LEV_DIS
SIM_DIS = {k: v.evaluate(p, 0.005, A_, G_) for k, p in P.items()}
v.PAR["LEVELS"] = LEV_REAL
SIM = {k: v.evaluate(p, 0.005, A_, G_) for k, p in P.items()}
DAT = {"OPT": arr(OPT), "INI": arr(INI)}


def usim(k, z, x):
    R = SIM[k]; return v.bilin(R["u"], R["xs"], R["zs"], np.asarray(x) / ELL, np.asarray(z) / ELL)


def modelo(k, zrows):
    return np.array([usim(k, zrows, np.full(len(zrows), x)) for x in XS])      # (3,20)


def aff(m, y):
    m = np.ravel(m); y = np.ravel(y); n = len(y)
    B, A = np.polyfit(m, y, 1); res = y - (A + B * m)
    s2 = (res**2).sum() / (n - 2); sxx = ((m - m.mean())**2).sum()
    return dict(A=A, B=B, seA=np.sqrt(s2 * (1 / n + m.mean()**2 / sxx)), seB=np.sqrt(s2 / sxx),
                rms=np.sqrt((res**2).mean()), chi2=(res**2).sum(), res=res)


def boot_rows(fun, nrow=20):
    out = []
    for _ in range(NB):
        out.append(fun(rng.integers(0, nrow, nrow)))
    return np.array(out)


def ci(x): return np.nanpercentile(x, [2.5, 97.5])


def main():
    Z = np.arange(1, 21.0)
    S = {k: modelo(k, Z) for k in P}
    N = {}                                    # numeros para el informe

    # ---- 1) dispersion izquierda-derecha (modelo-independiente: la simetria exige V_L = V_R)
    sd = {}
    for k in DAT:
        dd = DAT[k][0] - DAT[k][2]
        sd[k] = dict(mean=dd.mean(), sd=dd.std(ddof=1), se=dd.std(ddof=1) / np.sqrt(20), dd=dd)
    sigma = np.sqrt(0.5 * (sd["OPT"]["sd"]**2 + sd["INI"]["sd"]**2) / 2)       # sigma por lectura
    N["sigmaLR"] = sigma
    for k in sd: N[f"LRmean_{k}"] = sd[k]["mean"]; N[f"LRsd_{k}"] = sd[k]["sd"]; N[f"LRse_{k}"] = sd[k]["se"]
    # ---- 2) rango fisico: principio del maximo (solo posible si se conoce V_top)
    for k in DAT:
        N[f"max_{k}"] = DAT[k].max(); N[f"nover_{k}"] = int((DAT[k] > V0N).sum()); N[f"nlow_{k}"] = int((DAT[k] < 0.1).sum())
    # ---- 3) comparacion con niveles nominales (V0 = 10 V, intermedio 5 V)
    for k in DAT:
        r = DAT[k] - V0N * S[k]
        N[f"nom_rms_{k}"] = np.sqrt((r**2).mean()); N[f"nom_bias_{k}"] = r.mean()
        N[f"nom_chired_{k}"] = (r**2).sum() / sigma**2 / 60
        N[f"nom_r_{k}"] = np.corrcoef(S[k].ravel(), DAT[k].ravel())[0, 1]
    for k in DAT:      # calidad del campo (vs objetivo) con niveles de diseno y con niveles aplicados
        N[f"rmsdis_{k}"] = SIM_DIS[k]["rms"]; N[f"rmsreal_{k}"] = SIM[k]["rms"]
    N["levmid"] = LEV_REAL[1]
    for k in DAT:
        y = DAT[k].ravel(); zz3 = np.tile(Z, 3); pl = np.polyfit(zz3, y, 1)
        N[f"null_rms_{k}"] = y.std(); N[f"lin_rms_{k}"] = np.sqrt(((y - np.polyval(pl, zz3))**2).mean())
    # ---- 4) ajuste afin por diseno y conjunto (dos parametros globales = niveles reales)
    fit = {}
    for k in DAT:
        f = aff(S[k], DAT[k]); fit[k] = f
        for q in ("A", "B", "seA", "seB", "rms"): N[f"fit_{q}_{k}"] = f[q]
        N[f"fit_chired_{k}"] = f["chi2"] / sigma**2 / 58
    mj = np.concatenate([S["OPT"].ravel(), S["INI"].ravel()]); yj = np.concatenate([DAT["OPT"].ravel(), DAT["INI"].ravel()])
    fj = aff(mj, yj)
    for q in ("A", "B", "seA", "seB", "rms"): N[f"joint_{q}"] = fj[q]
    N["joint_chired"] = fj["chi2"] / sigma**2 / 118
    # robusto: excluir |res| > 3 MAD*1.4826 (hasta 3 pasadas)
    rob = {}
    for k in DAT:
        m, y = S[k].ravel(), DAT[k].ravel(); keep = np.ones(len(y), bool)
        for _ in range(3):
            f = aff(m[keep], y[keep]); r = y - (f["A"] + f["B"] * m)
            s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))); keep = np.abs(r) <= 3 * s
        f = aff(m[keep], y[keep]); rob[k] = dict(f=f, nex=int((~keep).sum()))
        N[f"rob_A_{k}"] = f["A"]; N[f"rob_B_{k}"] = f["B"]; N[f"rob_rms_{k}"] = f["rms"]; N[f"rob_nex_{k}"] = int((~keep).sum())
    # ---- 5) discriminacion entre modelos (cada dato contra cada modelo, ajuste afin propio)
    cross = {}
    for dk in DAT:
        for mk in S:
            f = aff(S[mk], DAT[dk]); r = np.corrcoef(S[mk].ravel(), DAT[dk].ravel())[0, 1]
            cross[(dk, mk)] = dict(rms=f["rms"], r=r, chi2=f["chi2"])
    for dk in DAT:
        other = "INI" if dk == "OPT" else "OPT"
        dchi = (cross[(dk, other)]["chi2"] - cross[(dk, dk)]["chi2"]) / sigma**2
        def fb(ix, dk=dk, other=other):
            a1 = aff(S[dk][:, ix], DAT[dk][:, ix]); a2 = aff(S[other][:, ix], DAT[dk][:, ix])
            return (a2["chi2"] - a1["chi2"]) / sigma**2
        lo, hi = ci(boot_rows(fb))
        N[f"dchi_{dk}"] = dchi; N[f"dchi_lo_{dk}"] = lo; N[f"dchi_hi_{dk}"] = hi
        for mk in S: N[f"cr_rms_{dk}_{mk}"] = cross[(dk, mk)]["rms"]; N[f"cr_r_{dk}_{mk}"] = cross[(dk, mk)]["r"]
    cn = {(dk, mk): ((DAT[dk] - V0N * S[mk])**2).sum() / sigma**2 for dk in DAT for mk in S}
    for dk in DAT:
        other = "INI" if dk == "OPT" else "OPT"
        def fbn(ix, dk=dk, other=other):
            return (((DAT[dk][:, ix] - V0N * S[other][:, ix])**2).sum() - ((DAT[dk][:, ix] - V0N * S[dk][:, ix])**2).sum()) / sigma**2
        lo, hi = ci(boot_rows(fbn))
        N[f"nchi_{dk}"] = cn[(dk, other)] - cn[(dk, dk)]; N[f"nchilo_{dk}"] = lo; N[f"nchihi_{dk}"] = hi
        for mk in S: N[f"ncr_rms_{dk}_{mk}"] = np.sqrt(((DAT[dk] - V0N * S[mk])**2).mean())
    # ---- 6) contraste entre disenos: dV = V_OPT - V_INI frente a du_sim = u_OPT - u_INI
    dV = DAT["OPT"] - DAT["INI"]; du = S["OPT"] - S["INI"]
    fc = aff(du, dV)
    def fcb(ix): return aff(du[:, ix], dV[:, ix])["B"]
    lo, hi = ci(boot_rows(fcb))
    N["con_B"] = fc["B"]; N["con_lo"] = lo; N["con_hi"] = hi; N["con_A"] = fc["A"]; N["con_r"] = np.corrcoef(du.ravel(), dV.ravel())[0, 1]
    N["du_max"] = np.abs(du).max(); N["du_min"] = du.min(); N["du_pmax"] = du.max(); N["du_maxV"] = np.abs(du).max() * V0N
    Sdu = ((du - du.mean())**2).sum(); N["rmsdu"] = du.std(); N["con_seteor"] = sigma * np.sqrt(2) / np.sqrt(Sdu)
    N["sigNeeded"] = V0N * np.sqrt(Sdu) / (5 * np.sqrt(2)); N["con_z"] = (fc["B"] - V0N) / (sigma * np.sqrt(2) / np.sqrt(Sdu))
    # ---- 7) pendiente axial dentro de Omega (z = 8..13 cm) y cociente entre disenos
    iw = np.where((Z >= 7.6) & (Z <= 13.3))[0]
    def slope(Dm, ix): return np.polyfit(np.tile(Z[ix], 3), Dm[:, ix].ravel(), 1)[0]
    sl = {k: slope(DAT[k], iw) for k in DAT}; ss = {k: slope(S[k], iw) for k in DAT}
    for k in DAT:
        b = []
        for _ in range(NB):
            r = iw[rng.integers(0, len(iw), len(iw))]
            b.append(np.polyfit(np.tile(Z[r], 3), DAT[k][:, r].ravel(), 1)[0])
        lo, hi = ci(b)
        N[f"sl_{k}"] = sl[k]; N[f"sl_lo_{k}"] = lo; N[f"sl_hi_{k}"] = hi
        N[f"slsim_{k}"] = ss[k]; N[f"slsimV_{k}"] = ss[k] * V0N; N[f"ez_exp_{k}"] = abs(sl[k]) * ELL / V0N; N[f"ez_sim_{k}"] = abs(ss[k]) * ELL
    rb = []
    for _ in range(NB):
        r = iw[rng.integers(0, len(iw), len(iw))]
        so, si = (np.polyfit(np.tile(Z[r], 3), DAT[k][:, r].ravel(), 1)[0] for k in ("OPT", "INI"))
        rb.append(so / si if abs(si) > 1e-9 else np.nan)
    N["ratio_exp"] = sl["OPT"] / sl["INI"]; N["ratio_lo"], N["ratio_hi"] = ci(np.array(rb)); N["ratio_sim"] = ss["OPT"] / ss["INI"]
    # ---- 8) componente transversal: detectabilidad con columnas a +-1 cm
    for k in DAT:
        ex_sim = (S[k][2] - S[k][0])[iw]
        N[f"LR_sim_{k}"] = np.abs(ex_sim).max() * V0N
        # senal del enfoque: u(+-1) - u(0) en el modelo, en volts nominales
        N[f"foc_sim_{k}"] = np.abs(0.5 * (S[k][0] + S[k][2]) - S[k][1])[iw].max() * V0N
    N["e_xi_noise"] = sigma * np.sqrt(2) / 2.0 * ELL / V0N * 1.0       # sigma_exi por fila (R-L)/(2 cm)
    # ---- 9) sensibilidad al supuesto sobre z
    esc = []
    for nom, zf in [("$z_i=i$ cm", lambda i: i), ("$z_i=1{,}05\\,i$ cm", lambda i: 1.05 * i),
                    ("$z_i=i-0{,}5$ cm", lambda i: i - 0.5), ("$z_i=i-1$ cm", lambda i: i - 1.0)]:
        zz = zf(np.arange(1, 21.0)); Ss = {k: modelo(k, zz) for k in P}; row = [nom]
        for dk in ("OPT", "INI"):
            for mk in ("OPT", "INI"):
                row.append((np.corrcoef(Ss[mk].ravel(), DAT[dk].ravel())[0, 1], np.sqrt(((DAT[dk] - V0N * Ss[mk])**2).mean())))
        esc.append(row)

    for dk, c in (("OPT", 1), ("INI", 4)):        # columna del modelo propio en 'esc'
        vals = [r[c][1] for r in esc]; N[f"escmin_{dk}"] = min(vals); N[f"escmax_{dk}"] = max(vals)
    # ============================ figuras ============================
    col = ["C0", "C1", "C2"]; lab = ["x = −1 cm", "x = 0", "x = +1 cm"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, k, t in zip(ax, ("OPT", "INI"), ("Diseño optimizado", "Diseño inicial")):
        for j in range(3): a.plot(Z, DAT[k][j], "o", color=col[j], ms=4, label=lab[j])
        zz = np.linspace(0.3, 20.5, 200); u0 = usim(k, zz, np.zeros_like(zz))
        a.plot([], [], "k-", label="modelo con los niveles aplicados (0; 6,69; 15,5 V)")
        a.plot(zz, V0N * u0, "k-", lw=1.5)
        a.fill_between(zz, V0N * u0 - 2 * sigma, V0N * u0 + 2 * sigma, color="k", alpha=.10, label="± 2σ (σ medida)")
        a.axhline(V0N, color="r", lw=.7, ls=":"); a.set_title(t); a.set_xlabel("z [cm] (desde el borde inferior)")
    ax[0].set_ylabel("potencial medido [V]"); ax[0].legend(fontsize=7, loc="upper left"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_medidas_vs_modelo.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, c in zip(("OPT", "INI"), ("C3", "C4")): ax[0].plot(Z, sd[k]["dd"], "o-", color=c, ms=4, lw=.7, label={"OPT": "optimizado", "INI": "inicial"}[k])
    ax[0].axhline(0, color="k", lw=.8); ax[0].fill_between([0, 21], -2 * sigma * np.sqrt(2), 2 * sigma * np.sqrt(2), color="gray", alpha=.15, label="±2√2 σ")
    ax[0].set_xlabel("z [cm]"); ax[0].set_ylabel("V(x=−1) − V(x=+1) [V]"); ax[0].set_title("Prueba de simetría (esperado: 0)"); ax[0].legend(fontsize=8)
    ax[1].plot(du.ravel() * 1, dV.ravel(), "o", ms=4, color="C5")
    xx = np.linspace(du.min(), du.max(), 20); ax[1].plot(xx, fc["A"] + fc["B"] * xx, "k-", label=f"ajuste: pendiente {fc['B']:.1f} V")
    ax[1].plot(xx, V0N * xx, "r--", label="pendiente esperada 15,5 V"); ax[1].axhline(0, color="gray", lw=.5); ax[1].axvline(0, color="gray", lw=.5)
    ax[1].set_xlabel("u$_{sim}$(opt) − u$_{sim}$(ini)"); ax[1].set_ylabel("V$_{opt}$ − V$_{ini}$ medido [V]"); ax[1].set_title("Contraste entre diseños"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig8_simetria_contraste.png"), dpi=140); plt.close(fig)

    # ============================ LaTeX: numeros y tablas ============================
    def fmt(x, n=2): return f"{x:.{n}f}".replace(".", "{,}")
    with open(os.path.join(OUT, "numeros.tex"), "w") as f:
        for kk, vv in N.items():
            key = kk.replace("_", "")
            f.write(f"\\newcommand{{\\n{key}}}{{{fmt(vv, 2) if isinstance(vv, (float, np.floating)) else vv}}}\n")
    # tabla de escenarios
    with open(os.path.join(OUT, "tabla_escenarios.tex"), "w") as f:
        f.write("\\begin{tabular}{lcccc}\\toprule\n& \\multicolumn{2}{c}{Datos optimizado} & \\multicolumn{2}{c}{Datos inicial}\\\\\n"
                "Supuesto de $z$ & modelo opt. & modelo ini. & modelo opt. & modelo ini.\\\\\\midrule\n")
        for r in esc:
            f.write(r[0] + " & " + " & ".join(f"$r={fmt(c[0])}$, {fmt(c[1])} V" for c in r[1:]) + " \\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    with open(os.path.join(OUT, "tabla_datos.tex"), "w") as f:
        f.write("\\begin{tabular}{r|ccc|ccc}\\toprule\n & \\multicolumn{3}{c|}{Optimizado [V]} & \\multicolumn{3}{c}{Inicial [V]}\\\\\n"
                "$z$ [cm] & $x=-1$ & $x=0$ & $x=+1$ & $x=-1$ & $x=0$ & $x=+1$\\\\\\midrule\n")
        for i in range(20):
            f.write(f"{i+1} & " + " & ".join(fmt(DAT[k][j][i]) for k in ("OPT", "INI") for j in range(3)) + " \\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    json.dump({k: float(x) for k, x in N.items()}, open(os.path.join(OUT, "resultados_experimento.json"), "w"), indent=1)
    for kk in sorted(N): print(f"{kk:18s} {N[kk]:.4g}")
    for r in esc: print(r)


if __name__ == "__main__":
    main()
