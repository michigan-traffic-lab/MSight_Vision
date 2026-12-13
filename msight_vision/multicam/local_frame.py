"""The site's local metric frame: east / north metres on the tangent plane at the site origin (WGS84).

The same frame the calibration tool and the localization stage use, so `en` values agree across stages (copied, not
imported: every release folder is self-contained).
"""
import numpy as np

_A = 6378137.0                 # WGS84 semi-major axis (m)
_E2 = 6.69437999014e-3         # WGS84 first eccentricity squared


class LocalFrame:
    """East/north metres relative to (lat0, lon0); mm-accurate over an intersection."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        s = np.sin(np.radians(self.lat0))
        w = 1.0 - _E2 * s * s
        self.m_per_deg_lat = np.radians(1.0) * _A * (1.0 - _E2) / w ** 1.5
        self.m_per_deg_lon = np.radians(1.0) * _A / np.sqrt(w) * np.cos(np.radians(self.lat0))

    def to_enu(self, lat, lon):
        lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
        return np.stack([(lon - self.lon0) * self.m_per_deg_lon, (lat - self.lat0) * self.m_per_deg_lat], axis=-1)

    def to_latlon(self, en):
        en = np.asarray(en, np.float64)
        return self.lat0 + en[..., 1] / self.m_per_deg_lat, self.lon0 + en[..., 0] / self.m_per_deg_lon
