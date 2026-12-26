"""Independent analytic, exchange, sensor and leaf checks for RAD-01."""
import math

import numpy as np
import pytest
import torch

from raymrt.air.canopy import canopy_layers, canopy_sources
from raymrt.air.humidity import LV
from raymrt.crown_radiation import CrownRadiation, beam_power, intercepted, reverse_beam_check
from raymrt.geometry import Scene
from raymrt.model import SurfaceModel
from raymrt.pedestrian import Pedestrians
from raymrt.radiation import SBC
from raymrt.rays import trace
from raymrt.wind import WindGrid


def tree(dtype=torch.float64, lad=1., wall=False):
    z = np.zeros((12, 12))
    if wall:
        z[3:9, 9] = 10.
    h = np.zeros_like(z)
    h[4:8, 4:8] = 8.
    return Scene(z, canopy_top=h, canopy_base=h / 2, leaf_area_density=lad, dtype=dtype)


def test_three_segments_both_directions():
    h = np.ones((1, 3))
    s = Scene(h * 0, canopy_top=3*h, canopy_base=h, leaf_area_density=-2*np.log([[.7, .6, .5]]))
    start = torch.tensor([[0., .5, 2.], [3. - 1.e-12, .5, 2.]], dtype=s.dtype)
    direction = start.new_tensor([[1., 0., 0.], [-1., 0., 0.]])
    deposit = start.new_zeros((2, 3))

    def record(ray, col, prefix, segment):
        deposit[ray, col] += intercepted(prefix, segment)

    path = trace(s, start, direction, True, record)
    np.testing.assert_allclose(deposit, [[.3, .28, .21], [.09, .20, .5]], atol=1e-12)
    np.testing.assert_allclose(deposit.sum(1) + (-path[4]).exp(), 1., atol=1e-12)


@pytest.mark.parametrize('angle', [90., 60., 15.])
def test_projected_aperture_and_beam_conservation(angle):
    s = tree()
    x = beam_power(s, angle, 180, 800, 64, max_rays=2000)
    reverse = reverse_beam_check(s, angle, 180, 800, 128)
    assert float(reverse["intercepted_W"].sum()) == pytest.approx(float(x["intercepted_W"].sum()), rel=.005)
    assert float(reverse["escaped_W"]) == pytest.approx(float(x["escaped_W"]), rel=.005)
    a = math.radians(angle)
    expected = 800 * (144 * math.sin(a) + 12 * 8.01 * math.cos(a))
    assert float(x["incoming_W"]) == pytest.approx(expected, abs=1e-8)
    assert abs(x["residual_W"]) < 1e-8
    if angle == 90:
        np.testing.assert_allclose(x["intercepted_W"], 800 * (1 - math.exp(-2)))
        np.testing.assert_allclose(x["solid_W"].view(12, 12)[4:8, 4:8], 800 * math.exp(-2))
    else:
        # Horizontal beam cross-section of a 4 x 4 m box. Chord lengths
        # increase linearly at the two edges, with a constant central part.
        b, c = 4 * math.sin(a), 4 * math.cos(a)
        tau = .5 * 16 / max(b, c)
        loss = 1 - math.exp(-tau)
        integral = abs(b-c)*loss + 2*min(b,c)*(1-loss/tau)
        assert x["intercepted_W"].sum() == pytest.approx(4*800*integral, rel=.005)


def test_wall_blocks_crown_and_budgets_are_batch_independent():
    s = tree(wall=True)
    a = beam_power(s, 15, 90, 800)
    assert a["intercepted_W"].sum() == 0
    assert a["solid_W"][s.n_top:].sum() > 0
    b = beam_power(s, 15, 90, 800, max_rays=150)
    torch.testing.assert_close(a['solid_W'], b['solid_W'])
    assert abs(a['residual_W']) < 1e-8


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-9)])
def test_reciprocal_exchange_and_isothermal_zero_net(dtype, tol):
    s = tree(dtype, wall=True)
    r = CrownRadiation(s, 4, 8, anisotropic_sky=True, max_rays=500)
    g = torch.from_numpy(r.exchange.toarray()) * r.area[:, None]
    assert (g - g.T).abs().max() < tol
    assert (g.diag()[s.tree_start:] > 0).all()
    one = torch.ones_like(s.area)
    assert (r.gather(one, 1.) + r.sky_fraction - 1).abs().max() < tol
    assert (r.sky_irradiance(radiance=lambda u: torch.ones_like(u[..., 0])/math.pi)
            - r.sky_fraction).abs().max() < tol
    sky = SBC * 303.15**4
    lw = r.longwave(one*.97, one*30, r.sky_irradiance(sky), .95, 30., sky, tolerance=1e-5)
    assert lw['absorbed'].abs().max() < .001


def test_anisotropic_sky_column_power_and_hot_cold_exchange():
    s = tree(wall=True)
    m = SurfaceModel(s, 4, 8, crown_scattering=.25, anisotropic_sky=True,
                     shortwave_tolerance=1e-8, longwave_tolerance=1e-8)
    leaf = torch.linspace(20., 40., s.n_tree, dtype=s.dtype)
    m.step(300, 60, 180, 800, 120, 30, 390, day_of_year=172, leaf_temperature=leaf)
    c = m.fluxes['crown']
    assert len(c['rn_W']) == 16 and c['area_m2'].sum() == 128 and c['leaf_area_m2'].sum() == 64
    torch.testing.assert_close(c['leaf_temperature_C'], leaf)
    torch.testing.assert_close(c['sw_absorbed_W'],
                               .75 * (c['direct_intercepted_W'] + c['diffuse_intercepted_W']))
    torch.testing.assert_close(c['rn_W'], c['sw_absorbed_W'] + c['lw_absorbed_in_W'] - c['lw_emitted_W'])
    assert c['lw_net_W'][0] > 0 > c['lw_net_W'][-1]
    old = m.fluxes['longwave_incident'].clone()
    after = m.diagnostic_longwave()
    assert not torch.allclose(after['incident'], old)
    assert torch.equal(old, m.fluxes['longwave_incident'])
    for name in ('sw_budget', 'lw_budget'):
        assert abs(m.fluxes[name]['residual / arriving']) < 1e-8


def test_observer_sees_farther_columns_at_their_own_radiance():
    s = tree()
    p = Pedestrians(s, [[2., 6.], [6., 6.]], n_mu=8, n_phi=16, max_rays=128, volume_crowns=True)
    one = torch.ones_like(s.area)
    torch.testing.assert_close(p.fluxes(one, 1., 1.), one.new_ones((2, 7)))
    assert torch.allclose(sum(p.view_fractions().values()), one[:2])
    # Column (6,6) is interior, hidden behind at least one other column
    # on oblique lines from (2,6) entering the west face.
    high = Pedestrians(s, [[2., 6.]], height=6., n_mu=16, n_phi=32, volume_crowns=True)
    far = torch.zeros_like(s.area)
    far[s.tree_start + 20:s.tree_start + 22] = 1.
    assert high.fluxes(far)[0, 3] > 0


def test_zero_leaf_area_and_unmodified_no_tree_path():
    s = tree(lad=0)
    m = SurfaceModel(s, 4, 8, crown_scattering=0.)
    m.step(300, 90, 180, 800, 0, 30, 390)
    assert m.fluxes['crown']['rn_W'].abs().sum() == 0
    assert torch.allclose(m.fluxes['direct'][:s.n_top], torch.full_like(s.area[:s.n_top], 800.))
    no = Scene(np.zeros((4,4)))
    for option in (None, .2):
        assert not SurfaceModel(no, 4, 8, crown_scattering=option).volume_crowns


def test_leaf_water_limited_rebalance_and_hum():
    s = tree()
    env = dict(q=.01, p_pa=101325, r_heat=60, r_vapour=100, r_stomata=200)
    def run(**kw):
        m = SurfaceModel(s, 4, 8, crown_scattering=.25)
        m.step(3600, 90, 180, 800, 100, 30, 390, leaf_forcing={**env, **kw})
        c = m.fluxes['crown']
        torch.testing.assert_close(c['latent_W'], LV*c['water_kg_s_total'])
        assert ((c['rn_W'] - c['sensible_W'] - c['latent_W']).abs() < .011*c['leaf_area_m2']).all()
        return c
    dry, closed, limited, wet = run(available_kg=0), run(stress=0), run(available_kg=.1), run()
    assert dry['used_kg'].sum() == closed['used_kg'].sum() == 0
    np.testing.assert_allclose(limited['used_kg'], .1)
    assert (dry['leaf_temperature_C'] > limited['leaf_temperature_C']).all()
    assert (limited['leaf_temperature_C'] > wet['leaf_temperature_C']).all()
    grid = WindGrid(s.height_np, res=1, z_faces=[0, 3, 5, 7, 9])
    mapping = canopy_layers(s, grid, 0., 1.)
    src = canopy_sources(mapping, limited['sensible_W'], limited['water_kg_s_total'])
    assert src['water_kg_s'].sum() * 3600 == pytest.approx(1.6)
    assert src['sensible_W'].sum() == pytest.approx(limited['sensible_W'].sum().item())
    with pytest.raises(ValueError):
        run(available_kg=-1)


def test_runner_opt_in_does_not_reuse_legacy_table(tmp_path):
    from test_io import _scene_files, _met_csv
    from raymrt.met import prepare_forcing, read_met
    from raymrt.rasters import read_domain
    from raymrt.runner import Settings, run

    dsm, dem, trees, _ = _scene_files(tmp_path)
    _met_csv(tmp_path / 'forcing.csv')
    weather = read_met(tmp_path / 'forcing.csv', 'America/Phoenix')
    forcing = prepare_forcing(weather, 33.45, -112.07).iloc[11:13].reset_index(drop=True)
    settings = Settings(crown_scattering=.25, spinup_days=0, n_theta=4, n_phi=8,
                        n_mu=4, n_phi_pedestrian=8, stride=3, precision='float32')
    series = []
    run(read_domain(dsm, dem, trees), forcing, settings, out_dir=None, cache_dir=tmp_path,
        on_step=lambda m, t: series.append(m.fluxes['crown']['rn_W'].clone()))
    assert len(series) == 2 and all(x.shape == (9,) and x.isfinite().all() for x in series)
    assert not list(tmp_path.glob('visibility_*.npz'))
