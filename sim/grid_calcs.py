"""Solar Sponge - how the platform computes transformer and network loading.

Every formula used by the live-operations view and the realtime stream lives here, so the
dashboard's "How it works" tab and docs/loading_calculations.md describe exactly this code.

Two independent paths are computed and compared every interval:

  Top-down (measured)   RDSS DT meter on the LT side gives per-phase V, I and PF
                        -> S per phase -> DT kVA loading K, neutral current, imbalance.
  Bottom-up (modelled)  sum of household, shop, pump, charger and inverter loads minus
                        rooftop PV (the v3 model's components), plus controller telemetry
                        for the devices Solar Sponge controls.

The difference between the two is the "unexplained" load; it is what the platform watches to
catch meter faults, theft, or a controller that reports ON while its appliance is off.

The thermal model follows IEC 60076-7 (difference-equation form, ONAN distribution transformer),
with the same constants as the v3 feeder model, but stepped every minute instead of every 15.
Voltage is an approximation (transformer impedance drop + a lumped LT-line drop); the v3 model
does not model voltage at all.
"""
import numpy as np

# ---------------------------------------------------------------- constants (v3-consistent)
PF_RES, PF_SHOP, PF_PUMP, PF_ERICK, PF_INV = 0.92, 0.90, 0.80, 0.97, 0.99
V_LL_NOM = 415.0                         # LT nominal line-to-line voltage
V_LN_NOM = V_LL_NOM / np.sqrt(3)         # 239.6 V
TAP_PU = 1.04                            # no-load secondary set ~433 V LL (common Indian DT tap)
Z_PU = {100: 0.040, 160: 0.045, 200: 0.045}   # % impedance (IS 1180 style values)
X_OVER_R = 2.0
LT_DROP_AT_RATED = 0.06                  # extra drop to the tail-end consumer at rated load (lumped)
NOLOAD_LOSS_PU = 0.0025                  # core loss, fraction of rating, always present
LOAD_LOSS_PU = 0.016                     # copper loss at rated load (same as v3_energy.py)

# IEC 60076-7, ONAN distribution transformer (same numbers as v3 ageing_day)
D_THETA_OR, R_LOSS, X_OIL, TAU_O = 52.0, 6.0, 0.8, 180.0
H_GR, Y_WND, TAU_W, K11, K21, K22 = 23.0, 1.6, 4.0, 1.0, 1.0, 2.0
THETA_REF = 98.0

V_MIN_PU, V_MAX_PU = 0.94, 1.06          # CEA supply-code style +/-6% LT band (alarm thresholds)


def power_factor(p_res, p_shop, p_pump, p_erick, p_inv_support=0.0):
    """Load-weighted aggregate PF of a DT from its load mix (kW of each class)."""
    parts = [(p_res, PF_RES), (p_shop, PF_SHOP), (p_pump, PF_PUMP), (p_erick, PF_ERICK)]
    p = sum(max(x, 0) for x, _ in parts)
    q = sum(max(x, 0) * np.tan(np.arccos(pf)) for x, pf in parts)
    return (p / np.hypot(p, q)) if p > 0 else 1.0, q


def phase_split(p_kw, q_kvar, shares):
    """Split three-phase P, Q by single-phase connection shares (sum to 1)."""
    s = np.asarray(shares, float)
    return p_kw * s, q_kvar * s


def dt_electrical(p_net_kw, q_kvar, kva_rating, shares):
    """Electrical state of one DT. Works on scalars or on time series (numpy arrays).

    p_net_kw  net active power at the DT (load - rooftop PV; negative = reverse flow)
    q_kvar    reactive power drawn by the load (PV inverters assumed at unity PF)
    shares    fraction of the load on phases R, Y, B (single-phase homes are not evenly spread)
    returns   S (kVA), K (p.u. loading), PF, per-phase V and I, neutral current, losses, voltages
    """
    p = np.atleast_1d(np.asarray(p_net_kw, float))
    q = np.atleast_1d(np.asarray(q_kvar, float))
    sh = np.asarray(shares, float)[:, None]                    # (3, 1)
    s_kva = np.hypot(p, q)
    k = s_kva / kva_rating
    pf = np.where(s_kva > 0, np.abs(p) / np.maximum(s_kva, 1e-9), 1.0)
    z = Z_PU.get(int(kva_rating), 0.045)
    r = z / np.sqrt(1 + X_OVER_R ** 2)
    x = r * X_OVER_R
    pph, qph = sh * p, sh * q                                  # (3, T)
    # drop across the transformer, per phase on a per-phase base (kVA/3):
    #   dV_pu ~ R_pu * P_pu + X_pu * Q_pu     (small-drop approximation)
    base_ph = kva_rating / 3.0
    v_ph_pu = TAP_PU - (r * pph + x * qph) / base_ph
    v_ph = v_ph_pu * V_LN_NOM
    v_dt = v_ph_pu.mean(axis=0)
    s_ph = np.hypot(pph, qph)
    i_ph = s_ph * 1000 / v_ph                                  # A per phase
    ang = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])[:, None]
    phi = np.arctan2(qph, np.where(pph == 0, 1e-9, pph))
    i_n = np.abs(np.sum(i_ph * np.exp(1j * (ang - phi)), axis=0))   # phasor sum = neutral current
    sin_phi = np.sqrt(np.clip(1 - pf ** 2, 0, None))
    v_tail = v_dt - LT_DROP_AT_RATED * np.maximum(k, 0) * (pf + 0.5 * sin_phi)
    i_rated = kva_rating * 1000 / (np.sqrt(3) * V_LL_NOM)
    imb = 100 * (i_ph.max(axis=0) - i_ph.mean(axis=0)) / np.maximum(i_ph.mean(axis=0), 1e-6)
    out = dict(s_kva=s_kva, k=k, pf=pf, v_dt_pu=v_dt, v_tail_pu=v_tail, v_ph=v_ph, i_ph=i_ph, i_n=i_n,
               i_rated=i_rated, imbalance_pct=imb, loss_kw=kva_rating * (NOLOAD_LOSS_PU + LOAD_LOSS_PU * k ** 2),
               headroom_kva=0.9 * kva_rating - s_kva)
    if np.ndim(p_net_kw) == 0:                                 # scalar in -> scalars out
        out = {kk: (vv[..., 0] if isinstance(vv, np.ndarray) else vv) for kk, vv in out.items()}
        out = {kk: (float(vv) if np.ndim(vv) == 0 else vv) for kk, vv in out.items()}
    return out


class ThermalIEC:
    """IEC 60076-7 difference equations (clause 8.2.3), any time step (minutes)."""

    def __init__(self, ambient_c, theta_o=None):
        self.amb = ambient_c
        self.theta_o = ambient_c + 15.0 if theta_o is None else theta_o
        self.dh1 = 0.0
        self.dh2 = 0.0

    def step(self, k, dt_min=1.0, ambient_c=None):
        if ambient_c is not None:
            self.amb = ambient_c
        k = max(k, 0.0)
        ult_o = D_THETA_OR * ((1 + R_LOSS * k ** 2) / (1 + R_LOSS)) ** X_OIL
        self.theta_o += dt_min / (K11 * TAU_O) * (ult_o - (self.theta_o - self.amb))
        self.dh1 += dt_min / (K22 * TAU_W) * (K21 * H_GR * k ** Y_WND - self.dh1)
        self.dh2 += dt_min / ((1 / K22) * TAU_O) * ((K21 - 1) * H_GR * k ** Y_WND - self.dh2)
        theta_h = self.theta_o + self.dh1 - self.dh2
        v = 2 ** ((theta_h - THETA_REF) / 6.0)       # relative ageing rate (non-thermally-upgraded paper)
        return dict(theta_o=self.theta_o, theta_h=theta_h, ageing_rate=v)


def feeder_loading(dt_s_kva, dt_loss_kw, conductor_amp=300.0, v_kv=11.0, pf=0.92):
    """11 kV feeder: sum of DT kVA plus DT losses -> current vs conductor ampacity (ACSR 'Dog' ~300 A)."""
    s = float(np.sum(dt_s_kva)) + float(np.sum(dt_loss_kw)) / pf
    i = s / (np.sqrt(3) * v_kv)
    return dict(s_kva=s, i_a=i, loading_pct=100 * i / conductor_amp)


def alarms(e, th):
    out = []
    if e["k"] > 1.2:
        out.append(("CRITICAL", f"loading {100 * e['k']:.0f}% > 120%"))
    elif e["k"] > 1.0:
        out.append(("WARN", f"loading {100 * e['k']:.0f}% > 100%"))
    if th["theta_h"] > 120:
        out.append(("CRITICAL", f"hot-spot {th['theta_h']:.0f} C > 120 C"))
    elif th["theta_h"] > 110:
        out.append(("WARN", f"hot-spot {th['theta_h']:.0f} C > 110 C"))
    if e["v_tail_pu"] < V_MIN_PU:
        out.append(("WARN", f"tail-end voltage {100 * e['v_tail_pu']:.1f}% < {100 * V_MIN_PU:.0f}%"))
    if e["v_dt_pu"] > V_MAX_PU:
        out.append(("WARN", f"DT voltage {100 * e['v_dt_pu']:.1f}% > {100 * V_MAX_PU:.0f}% (reverse flow)"))
    if e["imbalance_pct"] > 20:
        out.append(("INFO", f"phase imbalance {e['imbalance_pct']:.0f}%"))
    return out
