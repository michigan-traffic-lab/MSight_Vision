"""MultiCamFuser: one fuser for all cameras of a site (port of the field test's multicam_fuser v2 on v1, MSight-free).

The algorithm, the order of every operation and the floating-point arithmetic are those of the production fuser
(code_fusion_v2/inputs/sip/configs/multicam_fuser.py + multicam_fuser_v1.py, as run by run_mv.py); the class
constants are the production values (run_reloc.sh's MV_FUSER overrides, FUSER_CAL_K_PX=0, FUSER_SIGMA_PX=3). What was
removed is only what that configuration never reaches: the box-height correction (heights are 0 because detections
are ground contact points already), the leave-one-out calibration term (off since 2026-10-26) and the MSight data
classes (replaced by Measurement / FusedObject below).

A "sensor" is one image stream the fuser treats as a camera of its own. In production every upright view of every
camera is a sensor, named "<camera>__<view>"; the part before "__" is the physical camera (used by NEW_OWNER_M,
NEW_MAX_RANGE_M and SAME_CAM_JOIN_M).
"""
import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

_M_PER_DEG = 111320.0          # the fuser's own equirectangular frame (origin: its first detection)
VRU_IDS = {4, 5, 6}            # MSight category ids of pedestrians / two-wheelers


def camera_of(sensor):
    return sensor.split("__")[0]


@dataclass
class Measurement:
    """One detection as the fuser sees it."""
    sensor: str
    class_id: int              # 0 vehicle, 4 VRU (MSight ids; the tracker keeps the two apart)
    score: float
    lat: float
    lon: float
    pixel: tuple = None        # pixel in the image of the sensor's locmap (weights and gates), None: no locmap
    box: list = None           # image box in the sensor's image (x0, y0, x1, y1), passed on to the tracker
    raw: dict = None           # the input record, passed on to the output


@dataclass
class FusedObject:
    """One reported object of one fuser call."""
    fuser_id: int
    lat: float
    lon: float
    class_id: int
    score: float
    source: str                # the sensor whose detection drives the object
    sensors: list              # source first, then every other sensor that saw it in this call
    measurements: dict         # sensor -> Measurement
    velocity: np.ndarray       # east / north m/s (the fuser's frame)
    cov: np.ndarray            # covariance of the weighted mean of the members (m^2), before output smoothing


def _resolution_map(lat, lon):
    """Ground metres covered by one pixel step (max of the row and column directions); inf off the locmap."""
    lat = lat.astype(np.float64)
    lon = lon.astype(np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & (lat != 0) & (lon != 0)
    c = np.cos(np.radians(np.nanmedian(np.where(valid, lat, np.nan))))
    y, x = lat * _M_PER_DEG, lon * _M_PER_DEG * c
    with np.errstate(invalid="ignore"):            # off the locmap; masked to inf below
        gy_r, gy_c = np.gradient(y)
        gx_r, gx_c = np.gradient(x)
        res = np.maximum(np.hypot(gx_c, gy_c), np.hypot(gx_r, gy_r)).astype(np.float32)
    bad = ~valid
    bad[1:, :] |= ~valid[:-1, :]
    bad[:-1, :] |= ~valid[1:, :]
    bad[:, 1:] |= ~valid[:, :-1]
    bad[:, :-1] |= ~valid[:, 1:]
    res[bad] = np.inf
    return res


def _locmap_maps(z):
    """res / jac / layers of one locmap (npz with x_map = lat, y_map = lon per pixel)."""
    lat, lon = z["x_map"].astype(np.float64), z["y_map"].astype(np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & (lat != 0) & (lon != 0)
    c = np.cos(np.radians(np.nanmedian(np.where(valid, lat, np.nan))))
    with np.errstate(invalid="ignore"):    # NaN off the locmap
        dYdv, dYdu = np.gradient(np.where(valid, lat * _M_PER_DEG, np.nan))
        dXdv, dXdu = np.gradient(np.where(valid, lon * _M_PER_DEG * c, np.nan))
    layers = ({k: z[k].astype(np.float32) for k in ("res", "d_cal")}
              if all(k in z.files for k in ("res", "d_cal")) else None)
    return dict(res=_resolution_map(z["x_map"], z["y_map"]),
                jac=tuple(a.astype(np.float32) for a in (dXdu, dYdu, dXdv, dYdv)), layers=layers)


@dataclass
class _Detection:
    det: Measurement
    z: np.ndarray          # position, local metres (east, north)
    w: float               # how well the sensor resolves it: 1 / ground variance (m^-2)
    res: float             # m/px used in the gates
    vru: bool


@dataclass
class _Member:
    """One sensor's view of an object: its latest detection and its offset from the object."""
    det: Measurement
    z: np.ndarray
    w: float
    res: float
    t: float               # capture time of the latest detection
    since: float           # in the object since
    bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    drift: int = 0         # consecutive calls off its offset


@dataclass
class _Object:
    vru: bool
    born: float
    t: float               # time of p
    p: np.ndarray          # position, local metres
    seen: float            # last call it was seen
    src: str               # sensor the reported position comes from
    wait: int              # calls left before it is reported
    mem: dict              # sensor -> _Member
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hist: list = field(default_factory=list)     # [(t, z, sensor)] of the source sensor
    fast: tuple = None     # (object it keeps fitting, calls in a row) while held back
    corr: np.ndarray = field(default_factory=lambda: np.zeros(2))   # reported position = p + corr (see 6)
    corr_t: float = None


def _member(x, t, bias=None, since=None, drift=0):
    return _Member(x.det, x.z, x.w, x.res, t, t if since is None else since,
                   np.zeros(2) if bias is None else bias, drift)


class MultiCamFuser:
    """Keeps its own objects (positions in metres) and, every call:
      1. predicts every object to each sensor's capture time and matches that sensor's detections to the objects
         one-to-one (Hungarian, VRU with VRU, vehicles with vehicles). A sensor already in an object is compared after
         subtracting its offset in that object; a sensor new to it after subtracting the offset learnt between the
         two sensors at that place (see 7). Gates are metres plus GATE_PX pixels of ground at the detection;
      2. updates each matched object from the sensor that resolves it best (SWITCH_RATIO hysteresis). On a change of
         source the offset is set so the output continues, then decays with DECAY_S. A sensor whose detections drift
         from both its own offset and the learnt one is split off as an object of its own;
      3. starts an object from a detection matched to nothing (birth rules: NEW_JOIN_M, SAME_CAM_JOIN_M,
         NEW_MAX_RANGE_M, NEW_OWNER_M). Next to an object this sensor does not see yet it is held back WAIT_N calls;
      4. lets a held-back object that keeps fitting another sensor's object join it before it is reported;
      5. merges two objects of different sensors that one sensor saw together in fewer than SEEN_TOGETHER_N of the
         last MERGE_WIN calls: both moving alike (MERGE_*), or both still and close (STATIC_MERGE_*), or both still
         with a steady offset for STILL_LONG_S;
      6. drops a sensor unseen for MEMBER_TTL_S and an object unseen for OBJ_TTL_S, then reports each object seen in
         this call once, at its fused position: every sensor that saw it, offset removed and moved to the object's
         time, weighted by the inverse of its ground covariance R (see _cov). A sensor's weight ramps in over
         COV_RAMP_S after it joins, and the reported position follows the fused one with time constant COV_SMOOTH_S;
      7. learns, per pair of sensors, their offset on the ground in CELL_M cells from objects both see.
    """
    # association gates (metres; + pixels of ground at the detection; + growth with the time since the update)
    GATE_M = 2.5
    GATE_PX = 4.0
    GATE_GROW_MS = 2.0
    JOIN_M = 6.0                # a sensor new to a moving object (production override; v1 default 4.0)
    STATIC_JOIN_M = 2.0         # ... to a still one
    JOIN_COST_M = 1.0           # joining costs this much more than continuing
    TENTATIVE_COST_M = 1.5      # a held-back object's own sensor pays this to keep it
    # objects
    MAYBE_M = 15.0              # a new detection this close to an object of another sensor is held back (v1: 10.0)
    WAIT_N = 6                  # held back this many calls (v1: 3)
    NEW_JOIN_M = 4.0            # a detection matched to nothing joins an object another sensor started in this same
                                # call this close (+ the gate's pixels) instead of starting a second one (0: off)
    NEW_MAX_RANGE_M = 35.0      # a detection farther than this from its own camera never starts an object: far away it
                                # is most likely a frame of an object that did not merge (0: off)
    NEW_OWNER_M = 0.0           # >= 0: a detection starts an object only if its camera is no farther from it than the
                                # nearest other camera + this margin (the camera that owns the place starts it; every
                                # camera fuses in afterwards). A sensor split off an object also starts a new one only
                                # where it owns the place (-1: off)
    SAME_CAM_JOIN_M = 3.0       # a detection matched to nothing joins an object its own camera already sees through
                                # another view this close (m, + the gate's pixels), so one camera's overlapping views
                                # do not make two objects; and one this close to an object its own view already updated
                                # in this call (a second box of one object) is dropped (0: off)
    SAME_CAM_HOLD_M = 6.0       # a detection this close to an object its own sensor already sees is held back too,
                                # instead of reported at once (0: off)
    FAST_JOIN_M = 8.0           # early join of a held-back object (v1: 6.0)
    FAST_N = 2
    FAST_DISP_M = 2.5
    MEMBER_TTL_S = 1.0
    OBJ_TTL_S = 1.0
    BIAS_BETA = 0.1             # how fast a non-source sensor's offset follows its detections
    DECAY_S = 0.5               # the source sensor's offset decays with this time constant
    SWITCH_RATIO = 1.5
    MIN_SRC_AGE_S = 0.5
    DRIFT_M = 1.5
    DRIFT_PX = 2.0
    DRIFT_N = 3
    MOVING_MS = 1.0
    VEL_WIN_S = 0.6
    VEL_MIN_SPAN_S = 0.15
    HIST = 20
    # merging
    CAND_M = 15.0
    CAND_SLACK_M = 5.0          # room for the time alignment when picking candidate pairs
    MERGE_N = 2                 # (v1: 3)
    MERGE_WIN = 10              # calls of pair history the merge test looks at
    SEEN_TOGETHER_N = 8         # one sensor matching both objects this often in MERGE_WIN calls: two objects (v1: 3)
    MERGE_DV_MS = 4.0           # (v1: 3.0)
    MERGE_MAX_MED_M = 10.0
    MERGE_MAX_STD_M = 2.5       # (v1: 1.5)
    MERGE_ACROSS_M = 2.5        # two moving objects must be offset along their direction of travel
    STATIC_MERGE_M = 4.5
    STATIC_MERGE_STD_M = 1.0
    STILL_LONG_M = 8.0
    STILL_LONG_STD_M = 0.3
    STILL_LONG_S = 3.0
    # locmap resolution
    MIN_RES_M = 0.02
    # ground covariance of a detection: R = COV_SIGMA_PX^2 J J' + COV_FLOOR_M^2 I + calibration variance
    COV_SIGMA_PX = 3.0          # pixel noise (production FUSER_SIGMA_PX=3; v1 default 1.0)
    COV_FLOOR_M = 0.3
    CAL_K_PX = 0.0              # calibration error per m/px of the locmap's res layer (production FUSER_CAL_K_PX=0)
    CAL_ALPHA = 0.02            # calibration error growth per metre from the nearest calibration point (d_cal layer)
    COV_RAMP_S = 1.0
    COV_SMOOTH_S = 0.5
    # cross-sensor offset map
    CELL_M = 5.0
    OM_SETTLE_S = 1.0
    OM_STEP_M = 1.0
    OM_ALPHA = 0.05
    OM_MAX_M = 8.0
    OM_MIN_N = 20

    def __init__(self, locmap_of=None, camera_pos=None, **overrides):
        """locmap_of(sensor) -> path of the npz locmap the sensor's measurement pixels index (None: no locmap; average
        weight and gates). camera_pos: camera -> (lat, lon) of its nadir (NEW_MAX_RANGE_M, NEW_OWNER_M).
        overrides: class constants by name."""
        for k, v in overrides.items():
            if not hasattr(type(self), k) or not k.isupper():
                raise KeyError(f"unknown fuser parameter {k}")
            setattr(self, k, v)
        self.locmap_of = locmap_of or (lambda sensor: None)
        self.camera_pos = dict(camera_pos or {})
        self._sensor_maps = {}     # sensor -> its locmap's maps (see _maps)
        self._path_maps = {}       # locmap file -> maps
        self.origin = None         # (lat0, lon0, cos lat0)
        self.objs = {}             # oid -> _Object
        self.next_oid = 0
        self.pair_hist = {}        # (oid_a, oid_b) -> recent (offset, velocity a, velocity b), None = seen together
        self.still_since = {}      # (oid_a, oid_b) -> start of a steady still offset
        self.omap = {}             # (sensor_from, sensor_to, vru or None, ix, iy) -> [n, mean offset]

    # geometry
    def _pos(self, sensor):
        return self.camera_pos.get(camera_of(sensor))

    def _owns(self, cam, z):
        """NEW_OWNER_M: may sensor `cam` start an object at ground point z (no other camera is clearly closer)?"""
        if self.NEW_OWNER_M < 0 or self._pos(cam) is None:
            return True
        base = camera_of(cam)
        own = np.linalg.norm(z - self._xy(*self._pos(cam)))
        others = [np.linalg.norm(z - self._xy(*p)) for c, p in self.camera_pos.items() if c != base]
        return not others or own <= min(others) + self.NEW_OWNER_M

    def _xy(self, lat, lon):
        lat0, lon0, c = self.origin
        return np.array([(lon - lon0) * _M_PER_DEG * c, (lat - lat0) * _M_PER_DEG])

    def _latlon(self, p):
        lat0, lon0, c = self.origin
        return lat0 + p[1] / _M_PER_DEG, lon0 + p[0] / (_M_PER_DEG * c)

    def _maps(self, sensor):
        """The sensor's locmap-derived maps, computed once per locmap file (views of one camera may share one):
        res (m/px), jac (d ground metres / d pixel) and the calibration tool's layers (res, d_cal); None without
        a locmap, or for layers, a locmap without them (v1 weights and covariances, no calibration term)."""
        if sensor not in self._sensor_maps:
            path = self.locmap_of(sensor)
            if path is None:
                self._sensor_maps[sensor] = dict(res=None, jac=None, layers=None)
            else:
                key = str(path)
                if key not in self._path_maps:
                    self._path_maps[key] = _locmap_maps(np.load(path))
                self._sensor_maps[sensor] = self._path_maps[key]
        return self._sensor_maps[sensor]

    def _res_map(self, cam):
        return self._maps(cam)["res"]

    def _jac_map(self, cam):
        return self._maps(cam)["jac"]

    def _layers(self, cam):
        return self._maps(cam)["layers"]

    def _at(self, cam, det):
        """The layers at a detection's pixel, or None."""
        L, px = self._layers(cam), det.pixel
        if L is None or px is None:
            return None
        u, v = int(round(px[0])), int(round(px[1]))
        if not (0 <= v < L["res"].shape[0] and 0 <= u < L["res"].shape[1]):
            return None
        vals = {k: float(L[k][v, u]) for k in L}
        return vals if all(np.isfinite(x) for x in vals.values()) else None

    def _extra_var(self, a):
        """Calibration variance at a detection."""
        return (self.CAL_K_PX * a["res"]) ** 2 + (self.CAL_ALPHA * a["d_cal"]) ** 2

    def _cov(self, cam, m):
        """Ground covariance of a detection: pixel noise through the locmap, plus a floor and the calibration term."""
        J = self._jac_map(cam)
        px = m.det.pixel
        C = None
        if J is not None and px is not None:
            u, v = int(round(px[0])), int(round(px[1]))
            if 0 <= v < J[0].shape[0] and 0 <= u < J[0].shape[1]:
                M = np.array([[J[0][v, u], J[2][v, u]], [J[1][v, u], J[3][v, u]]], float)
                if np.all(np.isfinite(M)):
                    C = self.COV_SIGMA_PX ** 2 * M @ M.T + self.COV_FLOOR_M ** 2 * np.eye(2)
        if C is None:
            C = ((self.COV_SIGMA_PX * m.res) ** 2 + self.COV_FLOOR_M ** 2) * np.eye(2)
        a = self._at(cam, m.det)
        return C if a is None else C + self._extra_var(a) * np.eye(2)

    def _fused(self, o, tcam):
        """Reported position of o: covariance-weighted mean of its sensors' offset-free estimates, smoothed.
        Also returns the covariance of that mean."""
        est = []
        for c, m in o.mem.items():
            if m.t != tcam.get(c) or m.drift:
                continue
            k = 1.0 if c == o.src else min(max((m.t - m.since) / self.COV_RAMP_S, 0.0), 1.0)
            if k > 0:
                est.append((m.z - m.bias + o.v * (o.t - m.t), k * np.linalg.inv(self._cov(c, m))))
        target = np.zeros(2)
        if len(est) >= 2:
            target = np.linalg.solve(sum(W for _, W in est), sum(W @ y for y, W in est)) - o.p
        a = 0.0 if o.corr_t is None else 1.0 - np.exp(-max(o.t - o.corr_t, 0.0) / self.COV_SMOOTH_S)
        o.corr = o.corr + a * (target - o.corr)
        o.corr_t = o.t
        cov = np.linalg.inv(sum(W for _, W in est)) if est else self._cov(o.src, o.mem[o.src])
        return o.p + o.corr, cov

    def _detection(self, cam, det):
        """Position in metres and how well the sensor resolves it."""
        r = self._res_map(cam)
        px = det.pixel
        if r is None or px is None:                       # no locmap: average weight and gate
            res, w = 0.1, 1.0
        else:
            u, v = int(round(px[0])), int(round(px[1]))
            m = float(r[v, u]) if 0 <= v < r.shape[0] and 0 <= u < r.shape[1] else np.inf
            res, w = (min(m, 1.0), 1.0 / max(m, self.MIN_RES_M) ** 2) if np.isfinite(m) else (1.0, 1e-6)
        a = self._at(cam, det)
        if a is not None:                                 # weight = 1 / the detection's ground variance
            w = 1.0 / ((self.COV_SIGMA_PX * a["res"]) ** 2 + self.COV_FLOOR_M ** 2 + self._extra_var(a))
        return _Detection(det, self._xy(det.lat, det.lon), w, res, int(det.class_id) in VRU_IDS)

    # objects
    def _new(self, cam, x, t, now, wait):
        oid = self.next_oid
        self.next_oid += 1
        self.objs[oid] = _Object(x.vru, now, t, x.z.copy(), now, cam, wait, {cam: _member(x, t)},
                                 hist=[(t, x.z.copy(), cam)])
        return oid

    @staticmethod
    def _pred(o, t):
        return o.p + o.v * (t - o.t)

    def _velocity(self, o):
        """Least squares over the source sensor's raw positions in the last VEL_WIN_S."""
        h = [(t, z) for t, z, c in o.hist if c == o.src and o.t - t <= self.VEL_WIN_S]
        if len(h) >= 3 and h[-1][0] - h[0][0] >= self.VEL_MIN_SPAN_S:
            T = np.array([t for t, _ in h])
            Z = np.array([z for _, z in h])
            T = T - T.mean()
            o.v = (T[:, None] * (Z - Z.mean(0))).sum(0) / (T ** 2).sum()

    # 7. cross-sensor offset map
    def _cell(self, p):
        return int(np.floor(p[0] / self.CELL_M)), int(np.floor(p[1] / self.CELL_M))

    def _om_add(self, a, b, vru, p, s):
        """Sample s = z_b - z_a at p, both directions, per family and family-free; robust running mean."""
        ix, iy = self._cell(p)
        for key, val in (((a, b), s), ((b, a), -s)):
            for f in (vru, None):
                k = key + (f, ix, iy)
                e = self.omap.get(k)
                if e is None:
                    self.omap[k] = [1, val.copy()]
                    continue
                e[0] += 1
                d = val - e[1]
                n = float(np.linalg.norm(d))
                if n > self.OM_STEP_M:
                    d = d * (self.OM_STEP_M / n)
                e[1] = e[1] + max(1.0 / e[0], self.OM_ALPHA) * d

    def _om_get(self, a, b, vru, p):
        """Expected z_b - z_a at p from the cells around it, None with fewer than OM_MIN_N samples."""
        if a == b:
            return np.zeros(2)
        ix, iy = self._cell(p)
        for f in (vru, None):
            wsum, nsum, acc = 0.0, 0, np.zeros(2)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    e = self.omap.get((a, b, f, ix + dx, iy + dy))
                    if e is None:
                        continue
                    c = np.array([(ix + dx + 0.5) * self.CELL_M, (iy + dy + 0.5) * self.CELL_M])
                    w = e[0] * np.exp(-float(np.sum((c - p) ** 2)) / (2 * self.CELL_M ** 2))
                    wsum += w
                    nsum += e[0]
                    acc += w * e[1]
            if nsum >= self.OM_MIN_N and wsum > 0:
                return acc / wsum
        return None

    def _expected(self, o, cam, t):
        """Where sensor cam (not in o) should see o at t, relative to o's prediction; None if unknown."""
        ms = o.mem.get(o.src)
        off = self._om_get(o.src, cam, o.vru, self._pred(o, t))
        if off is None or ms is None:
            return None
        return off + ms.bias * np.exp(-max(t - ms.t, 0.0) / self.DECAY_S)

    def _learn(self, tcam):
        for o in self.objs.values():
            ms = o.mem.get(o.src)
            if ms is None or ms.t != tcam.get(o.src):
                continue
            for c, mc in o.mem.items():
                if c == o.src or mc.t != tcam.get(c) or mc.t - mc.since < self.OM_SETTLE_S or mc.drift:
                    continue
                sample = mc.z - (ms.z + o.v * (mc.t - ms.t))
                if float(np.linalg.norm(sample)) <= self.OM_MAX_M:
                    self._om_add(o.src, c, o.vru, ms.z, sample)

    # 1. association
    def _cost_matrix(self, oids, cam, D, tc):
        cost = np.full((len(oids), len(D)), 1e6)
        if not oids or not D:
            return cost
        O = [self.objs[k] for k in oids]
        Z = np.array([x.z for x in D])
        res = np.array([x.res for x in D])
        T = np.array([o.t for o in O])
        V = np.array([o.v for o in O])
        pred = np.array([o.p for o in O]) + V * (tc - T)[:, None]
        dt = np.maximum(tc - T, 0.0)
        mem = [o.mem.get(cam) for o in O]
        member = np.array([m is not None and tc - m.t <= self.MEMBER_TTL_S for m in mem])
        bias = np.zeros((len(O), 2))
        for i, (o, m, ok) in enumerate(zip(O, mem, member)):
            e = m.bias if ok else self._expected(o, cam, tc)
            if e is not None:
                bias[i] = e
        moving = np.linalg.norm(V, axis=1) > self.MOVING_MS
        held = np.array([o.wait > 0 for o in O])
        dist = np.linalg.norm(Z[None] - bias[:, None] - pred[:, None], axis=2)
        gate = (np.where(member, self.GATE_M, np.where(moving, self.JOIN_M, self.STATIC_JOIN_M))[:, None]
                + self.GATE_PX * res[None] + (self.GATE_GROW_MS * dt)[:, None])
        extra = np.where(member, np.where(held, self.TENTATIVE_COST_M, 0.0), self.JOIN_COST_M)[:, None]
        same_family = np.array([o.vru for o in O])[:, None] == np.array([x.vru for x in D])[None]
        ok = (dist <= gate) & same_family
        cost[ok] = (dist + extra)[ok]
        return cost

    # 2. update
    def _update(self, oid, obs, tcam, now):
        """Update a matched object; returns the sensors that drifted off it."""
        o = self.objs[oid]
        settled = [c for c in sorted(obs) if c == o.src or (c in o.mem and tcam[c] - o.mem[c].since >= self.MIN_SRC_AGE_S)]
        best = max(settled or sorted(obs), key=lambda c: obs[c].w)
        src = o.src if o.src in obs else best
        if src != best and obs[best].w > self.SWITCH_RATIO * obs[src].w:
            src = best
        ts, x = tcam[src], obs[src]
        m = o.mem.get(src)
        fresh = m is not None and ts - m.t <= self.MEMBER_TTL_S
        if src != o.src or not fresh:
            bias = x.z - self._pred(o, ts)                # continue from where the object is expected now
        else:
            bias = m.bias * np.exp(-max(ts - m.t, 0.0) / self.DECAY_S)
        o.src = src
        o.p, o.t = x.z - bias, ts
        o.mem[src] = _member(x, ts, bias, m.since if fresh else ts)
        o.hist.append((ts, x.z.copy(), src))
        del o.hist[:-self.HIST]
        self._velocity(o)
        o.seen = now
        drifted = []
        for cam in sorted(obs):
            if cam == src:
                continue
            y, tc = obs[cam], tcam[cam]
            resid = y.z - self._pred(o, tc)
            mc = o.mem.get(cam)
            if mc is None or tc - mc.t > self.MEMBER_TTL_S:
                o.mem[cam] = _member(y, tc, resid)
                continue
            limit = self.DRIFT_M + self.DRIFT_PX * y.res
            off = np.linalg.norm(resid - mc.bias) > limit
            if off:                                       # off its own offset; also off the learnt one?
                e = self._expected(o, cam, tc)
                off = e is None or np.linalg.norm(resid - e) > limit
            drift = mc.drift + 1 if off else 0
            if drift >= self.DRIFT_N:                    # not the same object any more
                del o.mem[cam]
                drifted.append(cam)
                continue
            o.mem[cam] = _member(y, tc, mc.bias + self.BIAS_BETA * (resid - mc.bias), mc.since, drift)
        if o.wait > 0:
            o.wait -= 1
        return drifted

    # 4. early join
    def _fast_join(self, assoc, tcam, now):
        """A held-back single-sensor object that keeps fitting another sensor's object joins it unreported."""
        for ob in sorted(k for k in assoc if k in self.objs and self.objs[k].wait > 0 and len(self.objs[k].mem) == 1):
            B = self.objs[ob]
            cb, mb = next(iter(B.mem.items()))
            if mb.t != tcam.get(cb):
                continue
            best, bd = None, None
            for oa, A in self.objs.items():
                if oa == ob or A.wait > 0 or A.vru != B.vru or A.seen != now:
                    continue
                ma = A.mem.get(cb)
                if ma is not None and mb.t - ma.t <= self.MEMBER_TTL_S:
                    continue                                   # this sensor already sees A as its own object
                e = self._expected(A, cb, mb.t)
                d = float(np.linalg.norm(mb.z - self._pred(A, mb.t) - (e if e is not None else 0.0)))
                if d <= self.FAST_JOIN_M + self.GATE_PX * mb.res and (bd is None or d < bd):
                    best, bd = oa, d
            t0, z0, _ = B.hist[0]
            moves_like = best is not None and float(np.linalg.norm((mb.z - z0) - self.objs[best].v * (mb.t - t0))) <= self.FAST_DISP_M
            B.fast = (best, B.fast[1] + 1 if B.fast and B.fast[0] == best else 1) if moves_like else None
            if B.fast and B.fast[1] >= self.FAST_N:
                A = self.objs[best]
                A.mem[cb] = dataclasses.replace(mb, bias=mb.z - self._pred(A, mb.t), since=mb.t, drift=0)
                assoc.setdefault(best, {})[cb] = assoc[ob][cb]
                del assoc[ob], self.objs[ob]

    # 5. merge
    def _merge(self, assoc, now):
        seen_now = sorted(oid for oid in assoc if oid in self.objs)
        cams_of = {oid: frozenset(c for c, m in self.objs[oid].mem.items() if now - m.t <= self.MEMBER_TTL_S) for oid in seen_now}
        obs_now = {oid: frozenset(assoc[oid]) for oid in seen_now}
        close = []
        if len(seen_now) >= 2:
            P = np.array([self.objs[k].p for k in seen_now])
            near = np.linalg.norm(P[:, None] - P[None], axis=2) <= self.CAND_M + self.CAND_SLACK_M
            close = [(seen_now[i], seen_now[j]) for i, j in zip(*np.nonzero(np.triu(near, 1)))]
        for a, b in close:
            A, B = self.objs[a], self.objs[b]
            if A.vru != B.vru:
                continue
            if obs_now[a] & obs_now[b]:                          # one sensor saw both at once: two objects
                h = self.pair_hist.setdefault((a, b), [])
                h.append(None)
                del h[:-self.HIST]
                continue
            if len(A.hist) < 3 or len(B.hist) < 3:
                continue
            off = A.p - self._pred(B, A.t)
            e = self._om_get(B.src, A.src, A.vru, A.p)
            if e is not None:
                off = off - e
            if np.linalg.norm(off) <= self.CAND_M:
                h = self.pair_hist.setdefault((a, b), [])
                h.append((off, A.v.copy(), B.v.copy()))
                del h[:-self.HIST]
        cand = []
        for (a, b), hs in sorted(self.pair_hist.items()):
            together = sum(x is None for x in hs[-self.MERGE_WIN:])
            hs = [x for x in hs if x is not None][-self.MERGE_WIN:]
            if a not in cams_of or b not in cams_of or together >= self.SEEN_TOGETHER_N or len(hs) < self.MERGE_N:
                continue
            h = np.array([x[0] for x in hs])
            med = float(np.median(np.linalg.norm(h, axis=1)))
            sd = float(np.linalg.norm(h.std(axis=0)))
            sa = float(np.median([np.linalg.norm(x[1]) for x in hs]))
            sb = float(np.median([np.linalg.norm(x[2]) for x in hs]))
            if sa > self.MOVING_MS and sb > self.MOVING_MS:
                dv = float(np.median([np.linalg.norm(x[1] - x[2]) for x in hs]))
                ok = dv <= self.MERGE_DV_MS and med <= self.MERGE_MAX_MED_M and sd <= self.MERGE_MAX_STD_M
                if ok:
                    u = np.mean([x[1] + x[2] for x in hs], axis=0)
                    u = u / (np.linalg.norm(u) or 1.0)
                    ok = abs(float(np.median(h @ np.array([-u[1], u[0]])))) <= self.MERGE_ACROSS_M
            elif sa <= self.MOVING_MS and sb <= self.MOVING_MS:
                ok = self._still_ok(a, b, med, sd, now)
            else:
                ok = False                                       # one moves, the other stands: never the same object
            if ok:
                cand.append((med + 2 * sd, a, b))
        merged = set()
        for _, a, b in sorted(cand):
            if a in merged or b in merged:
                continue
            A, B = self.objs[a], self.objs[b]
            # survivor: the reported one if only one is, else the older
            keep, gone = (a, b) if (A.wait == 0, -A.born, -a) >= (B.wait == 0, -B.born, -b) else (b, a)
            K, G = self.objs[keep], self.objs.pop(gone)
            for cam, m in G.mem.items():
                if now - m.t <= self.MEMBER_TTL_S and cam not in K.mem:
                    K.mem[cam] = dataclasses.replace(m, bias=m.z - self._pred(K, m.t), since=m.t, drift=0)
            K.wait = 0 if (K.wait == 0 or G.wait == 0) else min(K.wait, G.wait)
            assoc.setdefault(keep, {}).update(assoc.pop(gone, {}))
            merged |= {a, b}
        self.pair_hist = {k: v for k, v in self.pair_hist.items() if k[0] in self.objs and k[1] in self.objs}

    def _still_ok(self, a, b, med, sd, now):
        """Two still objects: close and steady, or a little further apart but steady for STILL_LONG_S."""
        if med <= self.STATIC_MERGE_M and sd <= self.STATIC_MERGE_STD_M:
            return True
        if med > self.STILL_LONG_M or sd > self.STILL_LONG_STD_M:
            self.still_since.pop((a, b), None)
            return False
        return now - self.still_since.setdefault((a, b), now) >= self.STILL_LONG_S

    def fuse(self, frames, now):
        """frames: sensor -> (capture time, [Measurement]) for the sensors with detections in this call; now: the
        call's time (the latest capture time of the cameras in it, with or without detections).
        Returns [FusedObject]."""
        dets, tcam = {}, {}
        for cam in sorted(frames):
            t, ms = frames[cam]
            tcam[cam] = float(t)
            xs = []
            for d in ms:
                if d.lat is None or d.lon is None:
                    continue
                if self.origin is None:
                    self.origin = (float(d.lat), float(d.lon), float(np.cos(np.radians(d.lat))))
                xs.append(self._detection(cam, d))
            dets[cam] = xs
        if self.origin is None:
            return []
        now = float(now)
        oids = sorted(self.objs)
        # 1. match every sensor's detections to the objects
        assoc, unmatched = {}, {}
        for cam in sorted(dets):
            D = dets[cam]
            used = set()
            if oids and D:
                cost = self._cost_matrix(oids, cam, D, tcam[cam])
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 1e6:
                        assoc.setdefault(oids[i], {})[cam] = int(j)
                        used.add(int(j))
            unmatched[cam] = [j for j in range(len(D)) if j not in used]
        # 2. update the matched objects; a sensor that drifted off becomes an object of its own
        split = []
        for oid in sorted(assoc):
            for cam in self._update(oid, {c: dets[c][j] for c, j in assoc[oid].items()}, tcam, now):
                split.append((cam, assoc[oid][cam], oid))
        for cam, j, left in split:
            for k in assoc:
                if assoc[k].get(cam) == j:
                    del assoc[k][cam]
            if not self._owns(cam, dets[cam][j].z):     # not its place: dropped, not a second object
                continue
            assoc[self._new(cam, dets[cam][j], tcam[cam], now, 0)] = {cam: j}
            # the owner split off, so the object it left is held only by cameras that do not own the place (their
            # offset pulled it away): that object goes, instead of living on as the owner's ghost
            o = self.objs.get(left)
            if self.NEW_OWNER_M >= 0 and o is not None and not any(self._owns(c, o.p) for c in o.mem):
                del self.objs[left]
                assoc.pop(left, None)
        # 3. unmatched detections start objects, held back next to an object this sensor does not see yet
        existing = sorted(self.objs)
        born_now = []
        for cam in sorted(unmatched):
            tc = tcam[cam]
            for j in unmatched[cam]:
                x = dets[cam][j]
                if self.NEW_JOIN_M > 0:
                    cand = [(float(np.linalg.norm(self.objs[k].p - x.z)), k) for k in born_now
                            if self.objs[k].vru == x.vru and cam not in self.objs[k].mem]
                    cand = [c for c in cand if c[0] <= self.NEW_JOIN_M + self.GATE_PX * x.res]
                    if cand:
                        k = min(cand)[1]
                        self.objs[k].mem[cam] = _member(x, tc)
                        assoc[k][cam] = j
                        continue
                if self.SAME_CAM_JOIN_M > 0:
                    base = camera_of(cam)
                    # a second box of one object from the same view (the view already updated an object this close
                    # in this call): a duplicate, dropped
                    if any(self.objs[k].vru == x.vru and cam in self.objs[k].mem and self.objs[k].mem[cam].t == tc
                           and np.linalg.norm(self.objs[k].p - x.z) <= self.SAME_CAM_JOIN_M + self.GATE_PX * x.res
                           for k in self.objs):
                        continue
                    cand = [(float(np.linalg.norm(self._pred(self.objs[k], tc) - x.z)), k) for k in self.objs
                            if self.objs[k].vru == x.vru and cam not in self.objs[k].mem
                            and any(c != cam and camera_of(c) == base and tc - m.t <= self.MEMBER_TTL_S
                                    for c, m in self.objs[k].mem.items())]
                    cand = [c for c in cand if c[0] <= self.SAME_CAM_JOIN_M + self.GATE_PX * x.res]
                    if cand:
                        k = min(cand)[1]
                        self.objs[k].mem[cam] = _member(x, tc)
                        if k in assoc:
                            assoc[k][cam] = j
                        continue
                if (self.NEW_MAX_RANGE_M > 0 and self._pos(cam) is not None
                        and np.linalg.norm(x.z - self._xy(*self._pos(cam))) > self.NEW_MAX_RANGE_M):
                    continue
                if not self._owns(cam, x.z):
                    continue

                def near_to(k):
                    o = self.objs[k]
                    if o.vru != x.vru:
                        return False
                    d = np.linalg.norm(self._pred(o, tc) - x.z)
                    if cam in o.mem and tc - o.mem[cam].t <= self.MEMBER_TTL_S:
                        return d <= self.SAME_CAM_HOLD_M
                    return d <= self.MAYBE_M
                near = any(near_to(k) for k in existing)
                oid = self._new(cam, x, tc, now, self.WAIT_N if near else 0)
                assoc[oid] = {cam: j}
                born_now.append(oid)
        # 4. held-back objects join early
        self._fast_join(assoc, tcam, now)
        # 5. merge objects of different sensors that are one object
        self._merge(assoc, now)
        # 6. expire, then report objects seen in this call and not held back, one each
        for oid in sorted(self.objs):
            o = self.objs[oid]
            o.mem = {c: m for c, m in o.mem.items() if now - m.t <= self.MEMBER_TTL_S}
            if now - o.seen > self.OBJ_TTL_S or not o.mem:
                del self.objs[oid]
        out = []
        for oid in sorted(assoc):
            o = self.objs.get(oid)
            if o is None or o.wait > 0 or o.src not in o.mem or o.seen != now:
                continue
            m = o.mem[o.src]
            p, cov = self._fused(o, tcam)
            lat, lon = self._latlon(p)
            others = [c for c in sorted(o.mem) if c != o.src and o.mem[c].t == tcam.get(c)]
            sensors = [o.src] + others
            out.append(FusedObject(oid, lat, lon, int(m.det.class_id), m.det.score, o.src, sensors,
                                   {c: o.mem[c].det for c in sensors}, o.v.copy(), cov))
        # 7. learn the cross-sensor offsets
        self._learn(tcam)
        self.still_since = {k: v for k, v in self.still_since.items() if k[0] in self.objs and k[1] in self.objs}
        return out
