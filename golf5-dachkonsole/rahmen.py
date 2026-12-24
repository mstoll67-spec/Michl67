"""Breiter Rahmen um die Dachkonsole 1K0 867 489 (Golf 5). Alle Masse in mm.
Z=0 ist der Dachhimmel (= Druckbett), +Y ist hinten, -Y ist vorne (Windschutzscheibe).
Aufruf: python3 rahmen.py   (braucht numpy, shapely, trimesh, manifold3d)
"""
import numpy as np, trimesh, shapely.geometry as sg

# --- HIER NACHMESSEN UND ANPASSEN ---------------------------------------
LAENGE       = 268.0  # Konsole aussen, vorne-hinten (aus Foto, +-4)
BREITE_HINT  = 192.0  # Konsole aussen hinten (aus Foto, +-5)
BREITE_VORN  = 193.0  # Konsole aussen vorne (aus Foto, +-5)
ECKE         = 24.0   # Eckenradius
BOGEN        = 4.0    # Woelbung der Vorder- und Hinterkante
HOEHE_HINT   = 45.0   # Himmel bis Sichtkante hinten (geschaetzt)
HOEHE_VORN   = 32.0   # Himmel bis Sichtkante vorne (geschaetzt)
ABFALL_VORN  = 8.0    # Sichtkante biegt vorne zum Himmel hin (geschaetzt)
ABFALL_HINT  = 3.0    # dito hinten (geschaetzt)
# --- GESTALTUNG ---------------------------------------------------------
BREITER      = 20.0   # Ueberstand am Himmel: Seiten und hinten
BREITER_VORN = 8.0    # Ueberstand vorne (Platz fuer Spiegel)
WAND         = 3.0
SPIEL        = 0.6    # Luft rund um die Konsole
TIEFE        = 1.6    # so tief sitzt der Konsolenrand im Rahmen
AUFLAGE      = 4.5    # Breite der Auflage unter dem Konsolenrand
# ------------------------------------------------------------------------

def outline(n=720):
    L, a, b = LAENGE/2, BREITE_HINT/2, BREITE_VORN/2
    t = np.linspace(-1, 1, 81)
    front = np.c_[t*b, -L + BOGEN*t**2]
    rear = np.c_[-t*a, L - BOGEN*t**2]
    p = sg.Polygon(np.r_[front, rear]).buffer(-ECKE, quad_segs=64).buffer(ECKE, quad_segs=64)
    r = sg.polygon.orient(p).exterior
    q = np.array([r.interpolate(s, normalized=True).coords[0] for s in np.arange(n)/n])
    d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    nrm = np.c_[d[:, 1], -d[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    for _ in range(6): nrm = (np.roll(nrm,1,0)+2*nrm+np.roll(nrm,-1,0))/4
    return q, nrm/np.linalg.norm(nrm, axis=1)[:, None]

P, N = outline()

def H(y):
    L = LAENGE/2
    h = HOEHE_VORN + (HOEHE_HINT-HOEHE_VORN)*(y+L)/(2*L)
    return h - ABFALL_VORN*np.clip((-y-L+55)/55, 0, None)**2 - ABFALL_HINT*np.clip((y-L+40)/40, 0, None)**2

u = np.clip(N[:, 1]+1, 0, 1)
FL = BREITER_VORN + (BREITER-BREITER_VORN)*u*u*(3-2*u)
RAND = 3.0
def skin(t): return RAND + (FL-RAND)*(1-t)**1.4     # t: 0 Himmel .. 1 Sichtkante

def sweep(section):
    """section: Liste (d, z), gegen den Uhrzeigersinn; d nach aussen, z(H)."""
    n, m, V = len(P), len(section), []
    for d, zf in section:
        d = np.broadcast_to(d, n)
        q = P + N*d[:, None]
        V.append(np.c_[q, np.broadcast_to(zf(H(q[:, 1])), n)])
    V = np.stack(V, 1).reshape(-1, 3)
    F = []
    for i in range(n):
        j = (i+1) % n
        for k in range(m):
            l = (k+1) % m
            a, b, c, e = i*m+k, i*m+l, j*m+k, j*m+l
            F += [[a, c, e], [a, e, b]]
    M = trimesh.Trimesh(V, F, process=True)
    if M.volume < 0: M.invert()
    assert M.is_watertight, 'nicht dicht'
    return M

fr = lambda t: (lambda h: t*h)
top = lambda dz: (lambda h: h-dz)
T = np.linspace(0, 1, 19)
def band(o, i, zlo, ztop_dz):
    f = lambda t: (lambda h: zlo + t*(h-ztop_dz-zlo))
    def d(t, off):
        h = H(P[:, 1]); return skin((zlo+t*(h-ztop_dz-zlo))/h) - off
    return sweep([(d(t,o), f(t)) for t in T] + [(d(t,i), f(t)) for t in T[::-1]])

def ring():
    s = []
    for t in T[:-1]: s.append((skin(t*.965), fr(t*.965)))
    s += [(skin(.965), fr(.965)), (RAND-.3, top(.4)), (RAND-.9, top(0)), (SPIEL, top(0)), (SPIEL, top(TIEFE)),
          (-AUFLAGE, top(TIEFE)), (-AUFLAGE, top(TIEFE+2.2)), (RAND-WAND, top(TIEFE+2.2+AUFLAGE+.6))]
    h = H(P[:, 1]); tt = 1-(TIEFE+2.2+AUFLAGE+.6)/h
    for t in np.linspace(1, 0, 16)[1:]:
        s.append((skin(t*tt)-WAND, (lambda t: lambda hh: t*(hh-(TIEFE+2.2+AUFLAGE+.6)))(t)))
    return sweep(s)

def box(y0, y1): return trimesh.creation.box(bounds=[[-400, y0, -5], [400, y1, 200]])
B = lambda op, *m: getattr(trimesh.boolean, op)(list(m), engine='manifold')

def build():
    R = ring()
    vorn, hint = B('intersection', R, box(-400, 0)), B('intersection', R, box(0, 400))
    # Lasche: fest an der hinteren Haelfte, schiebt sich 14 mm in die vordere
    fest = B('intersection', band(WAND-.6, WAND+2.4, 0, 11), box(0, 12))
    lose = B('intersection', band(WAND+.2, WAND+2.4, 0, 11), box(-14, .5))
    hint = B('union', hint, fest, lose)
    g = sweep([(8, lambda h: 0*h), (8, lambda h: 0*h+1.6), (SPIEL, lambda h: 0*h+1.6), (SPIEL, lambda h: 0*h)])
    return R, vorn, hint, B('intersection', g, box(-400, 0)), B('intersection', g, box(0, 400))

if __name__ == '__main__':
    R, v, h, gv, gh = build()
    for name, m in dict(rahmen_vorne=v, rahmen_hinten=h, schablone_vorne=gv, schablone_hinten=gh).items():
        m.export(name+'.stl')
        print(f'{name:17s} dicht={m.is_watertight} teile={m.body_count} '
              f'{"x".join(f"{e:.1f}" for e in m.extents)} mm  {m.volume/1000:.0f} cm3')
    print('Rahmen gesamt', R.extents.round(1), 'Ueberschneidung Haelften mm3', round(B('intersection', v, h).volume, 3))
