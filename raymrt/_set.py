"""CPU SET minute integration. Keep the clothing convergence test batch-wide."""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False, error_model="numpy")
def minutes_loop(minutes, skin, core, alfa, blood, evaporation, metabolic, hr, ra, op,
                 ta, tr, hc, vapour, w_max, q_res, c_res, area, shape_factor,
                 f_cl, r_cl, lr, i_cl, rm):
    clothing = np.empty_like(skin)
    sensible = np.empty_like(skin)
    w = np.empty_like(skin)
    resistance = 1.0 / (lr * f_cl * hc) + r_cl / (lr * i_cl)
    for _ in range(minutes - 1):
        for i in range(len(skin)):
            clothing[i] = (ra[i] * skin[i] + r_cl * op[i]) / (ra[i] + r_cl)
        for _ in range(150):
            moved = 0.0
            for i in range(len(skin)):
                hr[i] = 4.0 * 0.95 * 5.6697e-8 * ((clothing[i] + tr[i]) / 2.0 + 273.15) ** 3.0 * shape_factor
                ht = hr[i] + hc[i]
                ra[i] = 1.0 / (f_cl * ht)
                op[i] = (hr[i] * tr[i] + hc[i] * ta[i]) / ht
                new = (ra[i] * skin[i] + r_cl * op[i]) / (ra[i] + r_cl)
                delta = abs(new - clothing[i])
                if delta > moved:
                    moved = delta
                clothing[i] = new
            if moved <= 0.001:
                break
        for i in range(len(skin)):
            sensible[i] = (skin[i] - op[i]) / (ra[i] + r_cl)
            hf = (core[i] - skin[i]) * (5.28 + 1.163 * blood[i])
            sc = metabolic[i] - hf - q_res[i] - c_res[i]
            ss = hf - sensible[i] - evaporation[i]
            skin[i] += ss * area / (0.97 * alfa[i] * 70.0 * 60.0)
            core[i] += sc * area / (0.97 * (1 - alfa[i]) * 70.0 * 60.0)
            body = alfa[i] * skin[i] + (1 - alfa[i]) * core[i]
            cold = np.maximum(33.7 - skin[i], 0.0)
            warm = np.maximum(skin[i] - 33.7, 0.0)
            hot_core = np.maximum(core[i] - 36.8, 0.0)
            hot_body = np.maximum(body - (0.1 * 33.7 + 0.9 * 36.8), 0.0)
            flow = (6.3 + 120.0 * hot_core) / (1 + 0.5 * cold)
            blood[i] = np.minimum(np.maximum(flow, 0.5), 90.0)
            sweat = 0.68 * np.minimum(170.0 * hot_body * np.exp(warm / 10.7), 500.0)
            capacity = (np.exp(18.6686 - 4030.183 / (skin[i] + 235.0)) - vapour[i]) / resistance[i]
            if capacity == 0:
                capacity = 0.001
            wet = 0.06 + 0.94 * (sweat / capacity)
            diff = wet * capacity - sweat
            if wet > w_max[i]:
                wet = w_max[i]
                fraction = wet / 0.94
                sweat = fraction * capacity
                diff = 0.06 * (1.0 - fraction) * capacity
            if capacity < 0:
                sweat = diff = 0.0
                wet = w_max[i]
            w[i] = wet
            evaporation[i] = sweat + diff
            metabolic[i] = rm + 19.4 * cold * np.maximum(36.8 - core[i], 0.0)
            alfa[i] = 0.0417737 + 0.7451833 / (blood[i] + 0.585417)
    return sensible, w
