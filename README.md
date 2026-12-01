# Trabajo-final-de-laboratorio-II
Aqui se recopila todos los documentos, codigos, imagenes relacionados relacionados al proyecto de Laboratorio II.  Diseño inverso de electrodos 2D, campo de aceleracion y enfoque plano. 
pip install numpy scipy matplotlib
python vega_sim.py        # ~30 s, escribe todo en ./salida

Variables normalizadas: xi=x/l, zeta=z/l, u=phi/V0, e=-grad u; electrón: rho'' = grad u.
Todos los parámetros dados/elegidos están en el diccionario PAR (arriba del script).

Contenido de `salida/`:
- log.txt, resultados.json: todas las tablas numéricas
- fig1: verificación del solver (orden 2) e integrador RK4 (orden 4)
- fig2: geometrías (inicial, optimizada, control g=0) y mapas de |e - e_obj|
- fig3: evolución de la función objetivo (3 puntos iniciales)
- fig4: trayectorias y espacio de fases (xi, ángulo) en el plano de salida
- plan_medicion.csv: posiciones (cruces de 5 puntos) y u simulado, para medir; incluye puntos fuera de Omega
- disenos.npz: parámetros [h1,h2,h3,z1,z2,z3] de cada diseño

Parámetros/medidas pendientes (no se pueden simular): potenciales reales aplicados,
equipotencialidad de los trazos, incertidumbres de posición y tensión, comparación de u medido vs simulado.
