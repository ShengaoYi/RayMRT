"""Thermal comfort and heat stress indices from air temperature, humidity,
wind and the radiation at the pedestrian. All functions take numbers or
numpy arrays (broadcast together) and return deg C.

    utci             Universal Thermal Climate Index (Bröde et al. 2012, polynomial)
    pet              Physiological Equivalent Temperature (Höppe 1999, in the
                     corrected form of Walther & Goestchel 2018)
    set_star         Standard Effective Temperature (Gagge et al. 1986, ASHRAE 55
                     two-node model); with the outdoor Tmrt this is OUT_SET*
                     (Pickup & de Dear 2000)
    wbgt             Wet Bulb Globe Temperature outdoors, 0.7 Tnw + 0.2 Tg + 0.1 Ta,
                     with the natural wet bulb and the globe from their energy
                     balances (globe: ISO 7726; wick: Liljegren et al. 2008)
    globe_temperature, natural_wet_bulb
    heat_index       NOAA / NWS (Rothfusz 1990): air temperature and humidity only
    humidex          Masterson & Richardson (1979): air temperature and humidity only

Wind: ``utci`` wants the wind at 10 m (``wind_at_10m`` converts the wind at
body height the way UTCI defines it); the others want the wind at the body.

UTCI, PET and SET* were checked against pythermalcomfort 3.4.4
(tests/test_comfort.py). The PET here follows Walther & Goestchel, as
pythermalcomfort does; RayMan and SOLWEIG use the older VDI 3787 code,
whose values differ by up to a few K.
"""

from __future__ import annotations

import numpy as np

from ._utci_polynomial import polynomial
from ._perf import OPT

SBC = 5.67e-8
STANDARD_PRESSURE = 101325.0
UTCI_CLASSES = [(-40.0, "extreme cold stress"), (-27.0, "very strong cold stress"), (-13.0, "strong cold stress"),
                (0.0, "moderate cold stress"), (9.0, "slight cold stress"), (26.0, "no thermal stress"),
                (32.0, "moderate heat stress"), (38.0, "strong heat stress"), (46.0, "very strong heat stress"),
                (np.inf, "extreme heat stress")]            # upper bound of each class (deg C)


# ----------------------------------------------------------------------------- humidity
def saturation_pressure(t):
    """Saturation vapour pressure (Pa) over water (ice below 0 deg C); ASHRAE Fundamentals."""
    tk = np.asarray(t, float) + 273.15
    log_tk = np.log(tk)
    ice = np.exp(-5674.5359 / tk + 6.3925247 + tk * (-0.9677843e-2 + tk * (0.62215701e-6 + tk * (
        0.20747825e-8 - 0.9484024e-12 * tk))) + 4.1635019 * log_tk)
    water = np.exp(-5800.2206 / tk + 1.3914993 + tk * (-0.048640239 + tk * (0.41764768e-4 - 0.14452093e-7 * tk))
                   + 6.5459673 * log_tk)
    return np.where(tk < 273.15, ice, water)


def vapour_pressure(ta, rh):
    """Water vapour pressure (Pa) from air temperature (deg C) and relative humidity (%)."""
    return np.asarray(rh, float) / 100.0 * saturation_pressure(ta)


# ----------------------------------------------------------------------------- UTCI
def wind_at_10m(speed, height=1.1):
    """10 m wind for UTCI from the wind at ``height`` (Bröde et al. 2012:
    log profile over z0 = 0.01 m), va10 = va log(10 / 0.01) / log(height / 0.01)."""
    return np.asarray(speed, float) * np.log(10.0 / 0.01) / np.log(height / 0.01)


def utci(ta, tmrt, wind_10m, rh):
    """UTCI (deg C). ``wind_10m`` is limited to the range of the regression,
    0.5 to 17 m/s, and Tmrt - Ta to -30 ... 70 K; NaN outside -50 ... 50 deg C."""
    ta, tmrt = np.asarray(ta, float), np.asarray(tmrt, float)
    tk = ta + 273.15                                           # the saturation pressure UTCI was fitted with
    g = [-2836.5744, -6028.076559, 19.54263612, -0.02737830188, 0.000016261698, 7.0229056e-10, -1.8680009e-13]
    es = 2.7150305 * np.log1p(tk)                              # log1p as in the operational code
    for power, coefficient in enumerate(g):
        es = es + coefficient * tk ** (power - 2)
    pa = np.exp(es) * 0.01 * np.asarray(rh, float) / 100.0 / 10.0          # kPa
    v = np.clip(np.asarray(wind_10m, float), 0.5, 17.0)
    out = polynomial(ta, v, np.clip(tmrt - ta, -30.0, 70.0), pa)
    return np.where((ta >= -50.0) & (ta <= 50.0), out, np.nan)


def utci_class(value):
    """Index of the UTCI stress class (0 extreme cold ... 9 extreme heat); names in UTCI_CLASSES."""
    bounds = np.array([b for b, _ in UTCI_CLASSES[:-1]])
    return np.searchsorted(bounds, np.asarray(value, float), side="left")


# ----------------------------------------------------------------------------- PET
def _pet_parts(t_cr, t_sk, t_cl, ta, tr, v, vpa, work, clo, person, pressure_hpa):
    """Energy balances of core, skin and clothing and the whole-body balance
    (W m-2), Walther & Goestchel (2018). ``vpa`` in hPa, ``work`` in W."""
    e_skin, e_clo, h_vap, cb = 0.99, 0.95, 2.42e6, 3640.0
    weight, height, age = person["weight"], person["height"], person["age"]
    a_dubois = 0.202 * weight ** 0.425 * height ** 0.725
    lean = height * 100.0 / weight ** (1.0 / 3.0)
    if person["sex"] == "male":
        basal = 3.45 * weight ** 0.75 * (1.0 + 0.004 * (30.0 - age) + 0.01 * (lean - 43.4))
    else:
        basal = 3.19 * weight ** 0.75 * (1.0 + 0.004 * (30.0 - age) + 0.018 * (lean - 42.1))
    he = (work + basal) / a_dubois
    h = he                                                     # no external work
    i_m = 0.38
    fcl = 1.0 + 0.31 * clo
    f_a_cl = (173.51 * clo - 2.36 - 100.76 * clo * clo + 19.28 * clo ** 3.0) / 100.0
    a_clo = a_dubois * f_a_cl + a_dubois * (fcl - 1.0)
    f_eff = 0.696 if person["position"] == "standing" else 0.725
    a_r_eff = a_dubois * f_eff
    hc = 2.26 + 7.42 * v ** 0.67 if person["position"] == "standing" else 2.67 + 6.5 * v ** 0.67
    hc = np.maximum(3.0 * (pressure_hpa / 1013.25) ** 0.53, hc) * (pressure_hpa / 1013.25) ** 0.55
    # respiration
    t_exp = 0.47 * ta + 21.0
    flow = he * 1.44e-6
    c_res = 1010.0 * (ta - t_exp) * flow
    q_res = 0.623 * h_vap / pressure_hpa * (vpa - saturation_pressure(t_exp) / 100.0) * flow
    ere = c_res + q_res
    # blood flow
    sig_skin, sig_core = np.maximum(34.0 - t_sk, 0.0), np.maximum(t_cr - 36.6, 0.0)
    m_blood = np.minimum((6.3 + 75.0 * sig_core) / (1.0 + 0.5 * sig_skin), 90.0)
    alpha = 0.0417737 + 0.7451833 / (m_blood + 0.585417)
    t_body = alpha * t_sk + (1.0 - alpha) * t_cr
    # clothing
    r_cl = clo / 6.45
    f_a_cl = min(f_a_cl, 1.0)
    y = 1.0 if clo >= 2.0 else (height - 0.2) / height if clo > 0.6 else 0.5 if clo > 0.3 else 0.1
    r2 = a_dubois * (fcl - 1.0 + f_a_cl) / (6.28 * height * y)
    r1 = f_a_cl * a_dubois / (6.28 * height * y)
    htcl = 6.28 * height * y * (r2 - r1) / (r_cl * np.log(r2 / r1) * a_clo)
    # sweat and diffusion
    sweat = np.minimum(304.94 * np.maximum(t_body - (0.1 * 34.0 + 0.9 * 36.6), 0.0), 500.0)       # g m-2 h-1
    esw = h_vap / 1000.0 * sweat / 3600.0
    p_v_sk = saturation_pressure(t_sk) / 100.0
    lr = 1.67
    e_max = hc * lr / (1.0 + 0.92 * hc * r_cl) * (p_v_sk - vpa)
    e_max = np.where(e_max == 0, 0.001, e_max)
    w = esw / e_max
    over = w > 1
    esw = np.where(over & (esw - e_max < 0), e_max, esw)
    w = np.where(over, 1.0, w)
    esw = np.maximum(esw, 0.0)
    r_ecl = (1.0 / (fcl * hc) + r_cl) / (lr * i_m)
    evap = -((1.0 - w) * (p_v_sk - vpa) / r_ecl + esw)
    # radiation and convection
    tr4 = (tr + 273.15) ** 4.0
    r_bare = a_r_eff * (1.0 - f_a_cl) * e_skin * SBC * (tr4 - (t_sk + 273.15) ** 4.0) / a_dubois
    r_clo = f_eff * a_clo * e_clo * SBC * (tr4 - (t_cl + 273.15) ** 4.0) / a_dubois
    c_bare = hc * (ta - t_sk) * (1.0 - f_a_cl)
    c_clo = hc * (ta - t_cl) * a_clo / a_dubois
    exchange = (m_blood / 3600.0 * cb + 5.28) * (t_cr - t_sk)
    core = h + ere - exchange
    skin = r_bare + c_bare + evap + exchange - htcl * (t_sk - t_cl)
    cloth = c_clo + r_clo + htcl * (t_sk - t_cl)
    return core, skin, cloth, h + ere + r_bare + r_clo + c_bare + c_clo + evap


def pet(ta, tmrt, wind, rh, activity=80.0, clo=0.9, age=35.0, sex="male", weight=75.0, height=1.75,
        position="standing", pressure=STANDARD_PRESSURE):
    """PET (deg C): the air temperature of the reference room (Tmrt = Ta,
    0.1 m/s, 12 hPa vapour pressure, 80 W of light work, 0.9 clo) in which the
    body's heat balance is the same, at the core, skin and clothing
    temperatures of the actual environment. ``wind`` at body height (m/s),
    ``activity``: work on top of the basal metabolism (W)."""
    shape = np.broadcast(ta, tmrt, wind, rh).shape
    ta, tr, v, rh = (np.broadcast_to(np.asarray(a, float), shape).ravel() for a in (ta, tmrt, wind, rh))
    person = {"age": age, "sex": sex, "weight": weight, "height": height, "position": position}
    p_hpa = pressure / 100.0
    vpa = vapour_pressure(ta, rh) / 100.0
    good = np.isfinite(ta + tr + v + rh)
    out = np.full(ta.shape, np.nan)
    if not good.any():
        return out.reshape(shape)
    ta, tr, v, vpa = ta[good], tr[good], np.maximum(v[good], 0.0), vpa[good]

    def balance(x, pick=slice(None)):
        return np.stack(_pet_parts(x[0], x[1], x[2], ta[pick], tr[pick], v[pick], vpa[pick], activity, clo, person,
                                   p_hpa)[:3])

    # 1. core, skin and clothing temperatures of the actual environment: damped Newton on the three balances
    x = np.stack([np.full(ta.shape, 36.7), np.full(ta.shape, 34.0), 0.5 * (ta + tr)])
    todo = np.ones(ta.shape, bool)
    for _ in range(200):
        index = np.nonzero(todo)[0]
        if index.size == 0:
            break
        xi = x[:, index]
        if "pet_batch" in OPT and np.isscalar(pressure):
            # Same base state and three forward differences, one broadcast evaluation.
            trial = np.broadcast_to(xi[:, None, :], (3, 4, index.size)).copy()
            for k in range(3):
                trial[k, k+1] += 1e-4
            values = balance(trial, index)
            f = values[:, 0]
            jac = ((values[:, 1:] - f[:, None]) / 1e-4).transpose(2, 0, 1)
        else:
            f = balance(xi, index)
            jac = np.empty((index.size, 3, 3))
            for k in range(3):
                step = xi.copy()
                step[k] += 1e-4
                jac[:, :, k] = ((balance(step, index) - f) / 1e-4).T
        try:
            delta = np.linalg.solve(jac, -f.T[:, :, None])[:, :, 0].T
        except np.linalg.LinAlgError:
            break
        delta = np.clip(np.nan_to_num(delta), -3.0, 3.0)
        x[:, index] = xi + delta
        todo[index] = (np.abs(delta).max(axis=0) > 1e-6) | (np.abs(f).max(axis=0) > 1e-3)
    if todo.any():                                   # the few that did not settle: one at a time
        from scipy import optimize
        for i in np.nonzero(todo)[0]:
            one = slice(i, i + 1)
            x[:, i] = optimize.fsolve(lambda t: balance(np.asarray(t, float)[:, None], one)[:, 0],
                                      [36.7, 34.0, 0.5 * (ta[i] + tr[i])])

    # 2. the reference room with the same whole-body balance: Newton on its air temperature
    def room(t):
        return _pet_parts(x[0], x[1], x[2], t, t, 0.1, 12.0, 80.0, 0.9, person, p_hpa)[3]

    t = x[2].copy()
    for _ in range(100):
        f = room(t)
        slope = (room(t + 1e-3) - f) / 1e-3
        delta = np.clip(-f / slope, -10.0, 10.0)
        t = t + delta
        if np.abs(delta).max() < 1e-5:
            break
    out[good] = t
    return out.reshape(shape)


# ----------------------------------------------------------------------------- SET*
def set_star(ta, tmrt, wind, rh, met=1.2, clo=0.5, pressure=STANDARD_PRESSURE, position="standing",
             body_surface_area=1.8258, minutes=60):
    """Standard Effective Temperature (deg C): the two-node model of Gagge et
    al. (1986) as in ASHRAE 55, run for ``minutes`` from the neutral state.
    ``met``: metabolic rate (met, 58.2 W m-2), ``clo``: clothing; ``wind`` at body height."""
    shape = np.broadcast(ta, tmrt, wind, rh).shape
    ta, tr, v, rh = (np.broadcast_to(np.asarray(a, float), shape).astype(float).ravel() for a in (ta, tmrt, wind, rh))
    psk = lambda t: np.exp(18.6686 - 4030.183 / (t + 235.0))            # saturation pressure, torr
    vapour = rh / 100.0 * psk(ta)
    air_speed = np.maximum(v, 0.1)
    k_clo, body_weight, met_factor = 0.25, 70.0, 58.2
    c_sw, c_dil, c_str = 170.0, 120.0, 0.5
    skin_neutral, core_neutral, blood_neutral = 33.7, 36.8, 6.3
    alfa = np.full(ta.shape, 0.1)
    body_neutral = 0.1 * skin_neutral + 0.9 * core_neutral
    t_skin, t_core = np.full(ta.shape, skin_neutral), np.full(ta.shape, core_neutral)
    m_bl = np.full(ta.shape, blood_neutral)
    e_skin = np.full(ta.shape, 0.1 * met)
    atm = pressure / 101325.0
    r_clo = 0.155 * clo
    f_a_cl = 1.0 + 0.15 * clo
    lr = 2.2 / atm
    rm = met * met_factor
    m = np.full(ta.shape, met * met_factor)
    e_comfort = max(0.42 * (rm - met_factor), 0.0)
    i_cl = 0.45 if clo > 0 else 1.0
    w_max = 0.59 * air_speed ** -0.08 if clo > 0 else 0.38 * air_speed ** -0.29
    h_cc = np.maximum(3.0 * atm ** 0.53, 8.600001 * (air_speed * atm) ** 0.53)
    h_c_met = 5.66 * (met - 0.85) ** 0.39 if met > 0.85 else 0.0          # convection from the body's own movement
    h_cc = np.maximum(h_cc, h_c_met)
    shape_factor = 0.7 if position == "sitting" else 0.73
    h_r = np.full(ta.shape, 4.7)
    h_t = h_r + h_cc
    r_a = 1.0 / (f_a_cl * h_t)
    t_op = (h_r * tr + h_cc * ta) / h_t
    q_res = 0.0023 * m * (44.0 - vapour)
    c_res = 0.0014 * m * (34.0 - ta)
    w = np.zeros(ta.shape)
    compiled = ("set_loop" in OPT and minutes > 1 and np.isscalar(pressure)
                and np.isscalar(body_surface_area))
    if compiled:
        from ._set import minutes_loop
        q_sensible, w = minutes_loop(minutes, t_skin, t_core, alfa, m_bl, e_skin, m, h_r, r_a, t_op,
                                     ta, tr, h_cc, vapour, w_max, q_res, c_res, body_surface_area,
                                     shape_factor, f_a_cl, r_clo, lr, i_cl, rm)
    for _ in range(0 if compiled else minutes - 1):
        t_cl = (r_a * t_skin + r_clo * t_op) / (r_a + r_clo)
        for _ in range(150):
            h_r = 4.0 * 0.95 * 5.6697e-8 * ((t_cl + tr) / 2.0 + 273.15) ** 3.0 * shape_factor
            h_t = h_r + h_cc
            r_a = 1.0 / (f_a_cl * h_t)
            t_op = (h_r * tr + h_cc * ta) / h_t
            new = (r_a * t_skin + r_clo * t_op) / (r_a + r_clo)
            done = np.nanmax(np.abs(new - t_cl), initial=0.0) <= 0.001
            t_cl = new
            if done:
                break
        q_sensible = (t_skin - t_op) / (r_a + r_clo)
        hf_cs = (t_core - t_skin) * (5.28 + 1.163 * m_bl)
        s_core = m - hf_cs - q_res - c_res
        s_skin = hf_cs - q_sensible - e_skin
        t_skin = t_skin + s_skin * body_surface_area / (0.97 * alfa * body_weight * 60.0)
        t_core = t_core + s_core * body_surface_area / (0.97 * (1 - alfa) * body_weight * 60.0)
        t_body = alfa * t_skin + (1 - alfa) * t_core
        sk_sig = t_skin - skin_neutral
        warm_sk, colds = np.maximum(sk_sig, 0.0), np.maximum(-sk_sig, 0.0)
        c_reg = t_core - core_neutral
        c_warm, c_cold = np.maximum(c_reg, 0.0), np.maximum(-c_reg, 0.0)
        warm_b = np.maximum(t_body - body_neutral, 0.0)
        m_bl = np.clip((blood_neutral + c_dil * c_warm) / (1 + c_str * colds), 0.5, 90.0)
        m_rsw = np.minimum(c_sw * warm_b * np.exp(warm_sk / 10.7), 500.0)
        e_rsw = 0.68 * m_rsw
        r_ea = 1.0 / (lr * f_a_cl * h_cc)
        r_ecl = r_clo / (lr * i_cl)
        e_max = (psk(t_skin) - vapour) / (r_ea + r_ecl)
        e_max = np.where(e_max == 0, 0.001, e_max)
        p_rsw = e_rsw / e_max
        w = 0.06 + 0.94 * p_rsw
        e_diff = w * e_max - e_rsw
        wet = w > w_max
        w = np.where(wet, w_max, w)
        p_rsw = np.where(wet, w_max / 0.94, p_rsw)
        e_rsw = np.where(wet, p_rsw * e_max, e_rsw)
        e_diff = np.where(wet, 0.06 * (1.0 - p_rsw) * e_max, e_diff)
        gain = e_max < 0
        e_diff, e_rsw, w = np.where(gain, 0.0, e_diff), np.where(gain, 0.0, e_rsw), np.where(gain, w_max, w)
        e_skin = e_rsw + e_diff
        m = rm + 19.4 * colds * c_cold
        alfa = 0.0417737 + 0.7451833 / (m_bl + 0.585417)
    q_skin = q_sensible + e_skin
    p_s_sk = psk(t_skin)
    # the standard environment
    h_c_s = max(3.0 * atm ** 0.53, h_c_met, 3.0)
    h_t_s = h_c_s + h_r
    r_clo_s = 1.52 / (met + 0.6944) - 0.1835
    r_cl_s = 0.155 * r_clo_s
    f_a_cl_s = 1.0 + k_clo * r_clo_s
    f_cl_s = 1.0 / (1.0 + 0.155 * f_a_cl_s * h_t_s * r_clo_s)
    i_cl_s = 0.45 * h_c_s / h_t_s * (1 - f_cl_s) / (h_c_s / h_t_s - f_cl_s * 0.45)
    h_d_s = 1.0 / (1.0 / (f_a_cl_s * h_t_s) + r_cl_s)
    h_e_s = 1.0 / (1.0 / (lr * f_a_cl_s * h_c_s) + r_cl_s / (lr * i_cl_s))
    error = lambda t: q_skin - h_d_s * (t_skin - t) - w * h_e_s * (p_s_sk - 0.5 * psk(t))
    value = t_skin - q_skin / h_d_s
    for _ in range(100):
        e1 = error(value)
        new = value - 1e-4 * e1 / (error(value + 1e-4) - e1)
        moved = np.nanmax(np.abs(new - value), initial=0.0)
        value = new
        if moved < 1e-3:
            break
    return value.reshape(shape)


# ----------------------------------------------------------------------------- globe, wet bulb, WBGT
def _air(t):
    """Kinematic viscosity (m2 s-1) and thermal conductivity (W m-1 K-1) of air at t (deg C)."""
    return 1.33e-5 + 9.0e-8 * t, 0.0242 + 7.2e-5 * t


def globe_temperature(ta, radiant, wind, diameter=0.15, emissivity=0.95):
    """Temperature (deg C) of a globe thermometer from its heat balance,
    emissivity sigma (Tr^4 - Tg^4) = h (Tg - Ta), with the convection of ISO
    7726: the larger of forced, h = 6.3 v^0.6 / D^0.4, and natural,
    h = 1.4 (|Tg - Ta| / D)^0.25. This is the inverse of the ISO 7726 formula
    that gives Tmrt from a globe reading.
    ``radiant``: mean radiant temperature of the globe (deg C), i.e. computed
    with the globe's own absorptivities (black: 0.95 short- and longwave)."""
    ta, tr, v = np.broadcast_arrays(*(np.asarray(a, float) for a in (ta, radiant, wind)))
    forced = 6.3 * np.maximum(v, 0.0) ** 0.6 / diameter ** 0.4
    tr4 = (tr + 273.15) ** 4
    tg = 0.5 * (ta + tr)
    for _ in range(100):
        h = np.maximum(forced, 1.4 * (np.abs(tg - ta) / diameter) ** 0.25)
        f = emissivity * SBC * (tr4 - (tg + 273.15) ** 4) - h * (tg - ta)
        delta = f / (4 * emissivity * SBC * (tg + 273.15) ** 3 + np.maximum(h, 1e-6))
        tg = tg + delta
        if np.nanmax(np.abs(delta), initial=0.0) < 1e-7:
            break
    return tg


def natural_wet_bulb(ta, radiant, wind, rh, pressure=STANDARD_PRESSURE, diameter=0.007, emissivity=0.95):
    """Natural (unshielded, unventilated) wet-bulb temperature (deg C) from
    the heat and mass balance of the wick (Liljegren et al. 2008, Eq. 6):

        Tw = Ta - (L / cp) (Mw / Ma) (Pr / Sc)^0.56 (ew - ea) / (P - ew) + F / h

    h: convection of a cylinder across the wind, Nu = 0.281 Re^0.6 Pr^0.44
    (Bedingfield & Drew 1950); F = emissivity sigma (Tr^4 - Tw^4), the net
    radiation of the wick, with ``radiant`` its mean radiant temperature
    (deg C; wick: absorptivity 0.6 shortwave, 0.95 longwave, a vertical cylinder)."""
    ta, tr, v, rh = np.broadcast_arrays(*(np.asarray(a, float) for a in (ta, radiant, wind, rh)))
    nu, k = _air(ta)
    h = 0.281 * (np.maximum(v, 0.13) * diameter / nu) ** 0.6 * 0.71 ** 0.44 * k / diameter
    ea = vapour_pressure(ta, rh)
    tr4 = (tr + 273.15) ** 4
    latent = lambda t: (2.501 - 0.00237 * t) * 1e6
    factor = 0.622 / 1005.0 * (0.71 / 0.60) ** 0.56

    def residual(tw):
        ew = saturation_pressure(tw)
        return ta - latent(tw) * factor * (ew - ea) / (pressure - ew) + emissivity * SBC * (
            tr4 - (tw + 273.15) ** 4) / h - tw

    tw = ta - (100.0 - rh) / 5.0                                    # dew point as the start
    for _ in range(100):
        f = residual(tw)
        slope = (residual(tw + 1e-3) - f) / 1e-3
        delta = np.clip(-f / slope, -5.0, 5.0)
        tw = tw + delta
        if np.nanmax(np.abs(delta), initial=0.0) < 1e-6:
            break
    return tw


def wbgt(ta, globe, wet_bulb):
    """Outdoor WBGT (deg C) = 0.7 natural wet bulb + 0.2 globe + 0.1 air temperature (ISO 7243)."""
    return 0.7 * np.asarray(wet_bulb, float) + 0.2 * np.asarray(globe, float) + 0.1 * np.asarray(ta, float)


# ----------------------------------------------------------------------------- air temperature and humidity only
def heat_index(ta, rh):
    """NOAA / NWS heat index (deg C): Rothfusz regression with the NWS
    adjustments; the simple Steadman form below 80 deg F."""
    t = np.asarray(ta, float) * 9.0 / 5.0 + 32.0
    r = np.asarray(rh, float)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 6.83783e-3 * t * t
            - 5.481717e-2 * r * r + 1.22874e-3 * t * t * r + 8.5282e-4 * t * r * r - 1.99e-6 * t * t * r * r)
    dry = (r < 13) & (t >= 80) & (t <= 112)
    full = full - np.where(dry, (13 - r) / 4 * np.sqrt(np.clip(17 - np.abs(t - 95), 0, None) / 17), 0.0)
    humid = (r > 85) & (t >= 80) & (t <= 87)
    full = full + np.where(humid, (r - 85) / 10 * (87 - t) / 5, 0.0)
    out = np.where(0.5 * (simple + t) < 80.0, simple, full)
    return (out - 32.0) * 5.0 / 9.0


def humidex(ta, rh):
    """Humidex (deg C): Ta + 5/9 (e - 10), e the vapour pressure in hPa
    (Magnus form, as in the definition)."""
    ta = np.asarray(ta, float)
    e = 6.112 * 10.0 ** (7.5 * ta / (237.7 + ta)) * np.asarray(rh, float) / 100.0
    return ta + 5.0 / 9.0 * (e - 10.0)
