"""
Automatic tests for EPRAYA. Run with:  pytest tests
None of them needs an external program: the results are compared with exact solutions, with independent
constructions of the operators, or with symmetries that the spectrum must fulfil.
"""
import numpy as np
import pytest
import jax
import matplotlib.pyplot as plt
import epraya as epr
from scipy import constants as cte
jax.config.update("jax_enable_x64", True)

LEAD = {(2,0):3,(2,1):1,(2,2):1,(4,0):35,(4,1):7,(4,2):7,(4,3):1,(4,4):1,
        (6,0):231,(6,1):33,(6,2):33,(6,3):11,(6,4):11,(6,5):1,(6,6):1}
BH = cte.physical_constants["Bohr magneton"][0]/cte.h/1e12          # GHz/mT


def l2(ref, sim):
    """Relative L2 norm with a free scale: min_k |ref - k sim| / |ref|."""
    k = ref@sim/(sim@sim)
    return np.linalg.norm(ref-k*sim)/np.linalg.norm(ref)


def stevens_ref(S, k, q):
    """O_k^q built with the commutators [S-,T] from S+^k, independent of the tabulated expressions."""
    a = abs(q)
    def lower(S):
        m = np.arange(S, -S-1, -1)
        Sp = np.diag(np.sqrt(S*(S+1)-m[1:]*(m[1:]+1)), 1).astype(complex)
        T = np.linalg.matrix_power(Sp, k)
        for _ in range(k-a):
            T = Sp.conj().T@T-T@Sp.conj().T
        return m, T, np.linalg.matrix_power(Sp, a)
    m, T, P = lower(12.0)
    n = len(m)-a
    poly = np.polyfit(m[:n], [(T[i,i+a]/P[i,i+a]).real for i in range(n)], k-a)
    T = lower(S)[1]*LEAD[k,a]/poly[0]
    if q == 0:
        return T
    return (T+T.conj().T)/2 if q > 0 else (T-T.conj().T)/2j


def system(jaxmode=False, **par):
    Ham, Exp, _ = epr.Jstart() if jaxmode else epr.Start()
    Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [250, 420], 1024, 300
    for name, v in par.items():
        setattr(Exp if hasattr(Exp, name) else Ham, name, v)
    return Ham, Exp


def powder(Ham, Exp, M=30, jaxmode=False):
    return np.asarray((epr.JPowder if jaxmode else epr.Powder)(Ham, Exp, M=M, graph=False)[1])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("k,q", [(k, q) for k in (2, 4, 6) for q in range(k, -k-1, -1)])
def test_stevens(backend, k, q):
    S = 3.5
    class H: pass
    H.D, H.Bk2, H.Bk4, H.Bk6 = np.zeros((3,3)), [0.]*5, [0.]*9, [0.]*13
    getattr(H, f"Bk{k}")[k-q] = 1.0
    if backend == "numpy":
        O = epr.StevensO(*epr.Pauli(S), S, H, 8)
    else:
        O = np.asarray(epr.JStevensO(*epr.JPauli(S), S, H, 8))
    ref = stevens_ref(S, k, q)
    assert np.linalg.norm(O-ref) < 1e-5*np.linalg.norm(ref)


@pytest.mark.parametrize("jaxmode", [False, True])
def test_axial_powder_exact(jaxmode):
    """Axial S=1/2: exact powder spectrum (Aasa and Vanngard intensity) with a Lorentzian line."""
    gp, gz, w = 2.0026, 1.996, 0.5
    Ham, Exp = system(jaxmode, S=0.5, g=np.array([gp, gp, gz]), Hpp=[0., w], Frange=[325, 350], Points=4096)
    B = np.linspace(325, 350, 4096)
    x = (np.arange(4000)+.5)/4000
    g = np.sqrt(gp**2*(1-x*x)+gz**2*x*x)
    d, hw = B[:, None]-9.43/BH/g, np.sqrt(3)/2*w
    ref = (-d*hw/(d*d+hw*hw)**2)@(gp**2*(g*g+gz*gz)/g**3)
    assert l2(ref, powder(Ham, Exp, 40, jaxmode)) < 0.005


@pytest.mark.parametrize("S", [1, 1.5, 2.5])
def test_intensity_scales_with_spin(S):
    """The double integral must scale as S(S+1)."""
    di = [np.cumsum(powder(*system(S=s, g=np.array([2.]*3), Hpp=[2., 0.]))).sum() for s in (0.5, S)]
    assert di[1]/di[0] == pytest.approx(S*(S+1)/0.75, rel=1e-3)


COPPER = dict(S=0.5, I=1.5, g=np.array([2.05, 2.10, 2.30]), A=np.array([60., 90., 500.]),
              Q=np.array([-20., -60., 80.]), Hpp=[0., 2.], Frange=[250, 370])

@pytest.mark.parametrize("frame", ["Sampleframe", "Molframe"])
def test_powder_is_rotation_invariant(frame):
    """Rotating the whole sample or molecule cannot change a powder spectrum."""
    a = powder(*system(**COPPER), 40)
    b = powder(*system(**COPPER, **{frame: [20, 30, 40]}), 40)
    assert l2(a, b) < 0.03


def test_grid_depends_on_every_frame():
    """Tilting g, A and Q by the same angles is equivalent to no tilt at all."""
    a = powder(*system(**COPPER), 40)
    b = powder(*system(**COPPER, gframe=[30, 40, 0], Aframe=[30, 40, 0], Qframe=[30, 40, 0]), 40)
    assert l2(a, b) < 0.03


@pytest.mark.parametrize("jaxmode", [False, True])
def test_powder_of_a_full_g_tensor(jaxmode):
    """A (3,3) g tensor and its principal values are the same sample in a powder."""
    g, R = np.array([1.95, 2.05, 2.20]), epr.Rotmatrix(30, 40, 20)
    par = dict(S=0.5, Hpp=[2., 0.], Frange=[290, 360])
    a = powder(*system(jaxmode, g=g, **par), 30, jaxmode)
    b = powder(*system(jaxmode, g=R.T@np.diag(g)@R, **par), 30, jaxmode)
    assert l2(a, b) < 0.03


def test_sign_of_B43():
    """B43 -> -B43 is a rotation of 60 degrees around z: the powder spectrum does not change."""
    s = [powder(*system(S=2.5, g=np.array([2.]*3), D=np.array([-300., 0.]), Hpp=[3., 0.], Frange=[150, 550],
                        Bk4=[0, b, 0, 0, -0.58, 0, 0, 0, 0]), 40) for b in (30., -30.)]
    assert l2(*s) < 0.01


@pytest.mark.parametrize("jaxmode", [False, True])
def test_powder_when_some_transitions_appear_and_vanish(jaxmode):
    """S=5/2 with D near the microwave quantum: the number of resonances changes with the orientation, and losing one
    of them in a triangle cannot remove the others. The spectrum must not depend on the grid."""
    par = dict(S=2.5, g=np.array([2.]*3), D=[1200., 200.], Hpp=[4., 0.], Frange=[50, 600])
    a = powder(*system(jaxmode, **par), 50, jaxmode)
    b = powder(*system(jaxmode, **par), 25, jaxmode)
    assert l2(a, b) < 0.06


def test_backends_agree_narrow_lines():
    par = dict(S=1.5, g=np.array([1.96, 1.96, 1.97]), D=np.array([500., 1500.]), Hpp=[0., 0.5], Frange=[100, 500], Points=2048)
    a, b = powder(*system(**par), 40), powder(*system(True, **par), 40, True)
    assert l2(a, b) < 0.02


def pair(jaxmode, **par):
    Ham, Exp, _ = epr.Jmstart() if jaxmode else epr.Start(2)
    base = dict(S1=.5, S2=.5, I1=0, I2=0, g1=np.array([2.]*3), g2=np.array([2.]*3))
    for name, v in {**base, **par}.items():
        setattr(Ham, name, np.array(v) if isinstance(v, list) else v)
    setattr(Ham, "Hpp" if jaxmode else "Hpp1", [0., 2.])
    Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [200, 480], 1024, 300
    return np.asarray((epr.JMulpol if jaxmode else epr.Mulpol)(Ham, Exp, M=20, graph=False)[1])


@pytest.mark.parametrize("jaxmode", [False, True])
def test_pair_zero_field_splitting(jaxmode):
    """Coupled 1-1/2 pair: swapping the two centres cannot change the spectrum."""
    X = [700., 700., 1000.]
    a = pair(jaxmode, S1=1, S2=.5, X1_2=X, D1=[300., 0.])
    b = pair(jaxmode, S1=.5, S2=1, X1_2=X, D2=[300., 0.])
    assert l2(a, b) < 0.01


def test_uncoupled_pair_in_a_crystal():
    """Two centres without coupling: Music must give the sum of the two separate crystals."""
    g = [np.array([2.]*3), np.array([2.1]*3)]
    Ham, Exp, _ = epr.Start(2)
    Ham.S1, Ham.S2, Ham.g1, Ham.g2, Ham.Hpp1 = .5, .5, g[0], g[1], [0., 2.]
    Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [250, 420], 1024, 300
    both = epr.Music(Ham, Exp, graph=False, table=False)[1]
    one = [epr.Eresonant(*system(S=.5, g=x, Hpp=[0., 2.]), graph=False, table=False)[1] for x in g]
    assert np.allclose(both, one[0]+one[1], atol=1e-6*np.abs(both).max())


def test_three_centres_in_any_order():
    """Coupled pair plus an isolated centre: the numbering of the centres cannot change the crystal spectrum."""
    out = []
    for order, X in (([2.05, 2.1, 2.], "X1_2"), ([2., 2.05, 2.1], "X2_3")):
        Ham, Exp, _ = epr.Start(3)
        for i, g in enumerate(order, 1):
            setattr(Ham, f"S{i}", .5)
            setattr(Ham, f"g{i}", np.array([g]*3))
        setattr(Ham, X, [300., 300., 500.])
        Ham.Hpp1 = [0., 2.]
        Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [250, 400], 512, 300
        out.append(epr.Music(Ham, Exp, graph=False, table=False)[1])
    assert np.allclose(*out, atol=1e-6*np.abs(out[0]).max())


@pytest.mark.parametrize("jaxmode", [False, True])
def test_pair_hyperfine(jaxmode):
    X, A = [700., 700., 1000.], [150., 150., 300.]
    a = pair(jaxmode, I1=.5, X1_2=X, A1=A)
    b = pair(jaxmode, I2=.5, X1_2=X, A2=A)
    assert l2(a, b) < 0.01


def crystal_field(jaxmode, S, frames=None, **par):
    """Complete crystal-field term (Stevensrot) for a set of parameters."""
    Ham, Exp, _ = epr.Jstart() if jaxmode else epr.Start()
    Ham.S = S
    for name, v in par.items():
        setattr(Ham, name, np.array(v, float))
    for name, v in (frames or {}).items():
        setattr(Exp, name, v)
    if jaxmode:
        return np.asarray(epr.JStevensrot(*epr.JPauli(S), S, epr.Jchaframe(Ham, Exp), int(2*S+1), Exp))
    return epr.Stevensrot(*epr.Pauli(S), S, epr.chaframe(Ham, Exp), int(2*S+1), Exp)


@pytest.mark.parametrize("jaxmode", [False, True])
@pytest.mark.parametrize("S", [1, 1.5, 2.5])
def test_Bk2_rotates_with_the_sample(jaxmode, S):
    """The k=2 term must rotate in the same way when given as D or as Bk2 (B20 = D/3, B22 = E)."""
    fr = dict(Sampleframe=[20, 30, 40])
    a = crystal_field(jaxmode, S, fr, D=[700., 200.])
    b = crystal_field(jaxmode, S, fr, Bk2=[200., 0, 700./3, 0, 0])
    assert np.linalg.norm(a-b) < 1e-4*np.linalg.norm(a)


@pytest.mark.parametrize("jaxmode", [False, True])
def test_Bk2_takes_precedence_over_D(jaxmode):
    """As documented in StevensO: if both are given, only Bk2 is used."""
    B = [200., 0, 300., 0, 0]
    a, b = crystal_field(jaxmode, 1, D=[700., 0.], Bk2=B), crystal_field(jaxmode, 1, Bk2=B)
    assert np.linalg.norm(a-b) < 1e-4*np.linalg.norm(b)


@pytest.mark.parametrize("jaxmode", [False, True])
def test_full_tensor_is_kept(jaxmode):
    """A (3,3) g tensor must keep its off-diagonal elements."""
    g = np.array([[2.10, .05, .02], [.05, 2.20, 0], [.02, 0, 2.30]])
    Ham, Exp, _ = epr.Jstart() if jaxmode else epr.Start()
    Ham.g = g
    out = (epr.Jchaframe if jaxmode else epr.chaframe)(Ham, Exp)
    assert np.allclose(np.asarray(out.g), g, atol=1e-6)


@pytest.mark.parametrize("name", ["Mwdirection", "Qframe"])
def test_pair_experiment_attributes_reach_the_centre(name):
    _, Exp, _ = epr.Start(2)
    setattr(Exp, name+"2", [0, 1, 0])
    assert list(getattr(Exp.Mexp[1], name)) == [0, 1, 0]


def test_numbered_experiment_attributes():
    """Attributes used in the documentation: Exp.Freq1, Exp.Sampleframe2, ..."""
    _, Exp, _ = epr.Start(2)
    Exp.Freq1 = 9.5
    Exp.Sampleframe2 = [10, 30, 0]
    assert Exp.Mexp[0].Freq == 9.5 and list(Exp.Mexp[1].Sampleframe) == [10, 30, 0]


def crystal(Ham, Exp):
    return epr.Eresonant(Ham, Exp, graph=False, table=False)[1]


def average(spectrum, center, fwhm, n=21):
    """Average of the spectra over a Gaussian distribution of the parameters, one simulation for each value."""
    x = np.linspace(-3, 3, n)
    w = np.exp(-x*x/2)
    step = np.array(fwhm)/np.sqrt(8*np.log(2))
    return sum(b*spectrum(np.array(center)+a*step) for a, b in zip(x, w))


FRAMES = dict(gframe=[20, 35, 50], Aframe=[10, 60, 15], Dframe=[70, 25, 40], Sampleframe=[15, 25, 35])
STRAINED = dict(S=1.5, I=.5, g=np.array([1.98, 2.05, 2.12]), A=np.array([60., 80., 200.]), D=np.array([900., 150.]),
                Hpp=[1., .5], Frange=[150, 550], Points=2048, **FRAMES)

@pytest.mark.parametrize("name,fwhm", [("g", [0, .03, 0]), ("D", [60., 0]), ("D", [0, 30.]), ("A", [0, 0, 60.])])
def test_strain_in_a_crystal(name, fwhm):
    """With every frame rotated, the strain must give the explicit average over the distribution."""
    par = dict(STRAINED, Fdirection=[.3, -.5, .8], Mwdirection=[.8, 0, -.3])
    ref = average(lambda v: crystal(*system(**{**par, name: v})), STRAINED[name], fwhm, 41)
    assert l2(ref, crystal(*system(**par))) > 0.05
    assert l2(ref, crystal(*system(**par, **{name+"Strain": fwhm}))) < 0.01


@pytest.mark.parametrize("name,fwhm", [("g", [0, 0, .03]), ("D", [40., 0])])
def test_strain_in_a_powder(name, fwhm):
    par = dict(S=1, g=np.array([1.98, 2.05, 2.12]), D=np.array([600., 60.]), Hpp=[1., .5], Frange=[280, 400], **FRAMES)
    ref = average(lambda v: powder(*system(**{**par, name: v}), 15), par[name], fwhm, 15)
    assert l2(ref, powder(*system(**par), 15)) > 0.05
    assert l2(ref, powder(*system(**par, **{name+"Strain": fwhm}), 15)) < 0.01


def test_strain_of_an_isotropic_line():
    """Isotropic g with a distribution of g as a whole: a single Gaussian of known width."""
    gs = 0.02
    B0 = 9.43/BH/2.
    pp = 2*B0*gs/2./np.sqrt(8*np.log(2))
    a = powder(*system(S=.5, g=np.array([2.]*3), gStrain=gs, Hpp=[0., 1.], Frange=[300, 375]), 15)
    b = powder(*system(S=.5, g=np.array([2.]*3), Hpp=[pp, 1.], Frange=[300, 375]), 15)
    assert np.allclose(a, b, atol=5e-3*np.abs(b).max())


@pytest.mark.parametrize("crystalmode", [False, True])
def test_strain_of_each_centre(crystalmode):
    """Two centres with a negligible coupling and with no coupling at all, each one with its own strain."""
    out = []
    for X in (0., 1e-3):
        Ham, Exp, _ = epr.Start(2)
        Ham.S1, Ham.S2, Ham.g1, Ham.g2, Ham.Hpp1 = 1, .5, np.array([2.]*3), np.array([2.15]*3), [2., 0.]
        Ham.D1, Ham.DStrain1, Ham.gStrain2 = [400., 0.], [100., 0.], [.02, .02, .05]
        Ham.X1_2 = [X]*3
        Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [280, 380], 512, 300
        out.append(epr.Music(Ham, Exp, graph=False, table=False)[1] if crystalmode
                   else epr.Mulpol(Ham, Exp, M=20, graph=False)[1])
    assert l2(*out) < 0.02


@pytest.mark.parametrize("par", [dict(S=.5, DStrain=[50., 0]), dict(S=.5, AStrain=10.), dict(S=1, gStrain=[-.01, 0, 0]),
                                 dict(S=1, DStrain=[1., 2., 3.])])
def test_strain_without_meaning_is_refused(par):
    with pytest.raises(ValueError):
        powder(*system(**par), 5)


def test_strain_is_refused_in_jax():
    Ham, _, _ = epr.Jstart()
    with pytest.raises(NotImplementedError):
        Ham.gStrain = [.01, .01, .01]
    Ham, _, _ = epr.Jmstart()
    with pytest.raises(NotImplementedError):
        Ham.DStrain1 = [10, 0]


def briggs(Ham, Exp, Vary, data, **kw):
    """Fit with ADAM without showing the final figure."""
    show, plt.show = plt.show, lambda *a, **k: None
    try:
        return epr.Briggs(Ham, Exp, Vary, data, **kw)
    finally:
        plt.show = show
        plt.close("all")


def test_briggs_recovers_a_simple_spin():
    """S=1/2 without nuclei: the zero-field Hamiltonian is null and the gradient must be finite."""
    true = np.array([2.05, 2.08, 2.26])
    Ham, Exp = system(True, S=0.5, g=true, Hpp=[3., 0.5], Frange=[260, 350], Points=256)
    data = powder(Ham, Exp, 12, True)
    Ham.g = np.array([2.045, 2.085, 2.255])
    _, _, Vary = epr.Jstart()
    Vary.g = [2.0, 2.1, 2.0, 2.2, 2.2, 2.3]
    fitted, fit = briggs(Ham, Exp, Vary, data, maximal=150, M=12)
    assert np.allclose(np.asarray(fitted.g), true, atol=1e-3)
    assert np.all(np.isfinite(fit.paramerrors))


def test_briggs_uses_the_nucleus_in_the_result():
    """The final spectrum must include the nuclear Zeeman term used during the fit."""
    Ham, Exp = system(True, S=0.5, I=1, g=np.array([2.009, 2.006, 2.002]), A=np.array([15., 15., 95.]),
                      Hpp=[0.5, 0.1], Frange=[325, 347], Points=400)
    data = np.asarray(epr.JPowder(Ham, Exp, Nucl="14N", M=8, graph=False)[1])
    _, _, Vary = epr.Jstart()
    Vary.A = [5., 30., 5., 30., 60., 130.]
    fitted, fit = briggs(Ham, Exp, Vary, data, maximal=2, M=8, Nucl="14N")
    ref = np.asarray(epr.JPowder(fitted, Exp, Nucl="14N", M=8, graph=False)[1])
    assert l2(ref, np.asarray(fit.spc)) < 1e-3


def test_briggs_fits_a_coupled_pair():
    Ham, Exp, Vary = epr.Jmstart()
    Ham.S1, Ham.S2, Ham.I1, Ham.I2 = 0.5, 0.5, 0, 0
    Ham.g1, Ham.g2 = np.array([2.05, 2.05, 2.25]), np.array([2.]*3)
    Ham.X1_2, Ham.Hpp = np.array([700., 700., 1000.]), [0., 2.]
    Exp.Freq, Exp.Frange, Exp.Points, Exp.Temperature = 9.43, [240, 400], 256, 300
    data = np.asarray(epr.JMulpol(Ham, Exp, M=6, graph=False)[1])
    Ham.g1 = np.array([2.04, 2.06, 2.24])
    start = np.asarray(epr.JMulpol(Ham, Exp, M=6, graph=False)[1])
    Vary.g1 = [2.0, 2.1, 2.0, 2.1, 2.2, 2.3]
    _, fit = briggs(Ham, Exp, Vary, data, maximal=15, M=6)
    assert fit.chi2 < np.sum((start/np.linalg.norm(start)-data/np.linalg.norm(data))**2)
    assert np.all(np.isfinite(fit.paramerrors))
