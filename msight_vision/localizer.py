import numpy as np


class LocalizerBase:
    def __init__(self):
        pass

    def localize(self):
        raise NotImplementedError(
            "This method should be overridden by subclasses")


class HashLocalizer(LocalizerBase):
    """Hash-based localizer for 2D images.
    This localizer looks up the pixel values in a hash table to find the corresponding location in the image.
    """

    def __init__(self, lat_map, lon_map):
        super().__init__()
        self.lat_map = lat_map
        self.lon_map = lon_map

    def localize(self, detection2d_result):
        h, w = self.lat_map.shape[:2]
        for obj in detection2d_result.object_list:
            bottom_center_x = int(obj.pixel_bottom_center[0])
            bottom_center_y = int(obj.pixel_bottom_center[1])
            # the OBB corner mean is not guaranteed to lie inside the image:
            # x==w / y==h raises IndexError, negative values silently wrap to the
            # opposite map edge and return a wrong location — leave such objects
            # unlocalized (lat/lon None) instead
            if not (0 <= bottom_center_x < w and 0 <= bottom_center_y < h):
                obj.lat = None
                obj.lon = None
                continue
            lat = self.lat_map[bottom_center_y, bottom_center_x,]
            lon = self.lon_map[bottom_center_y, bottom_center_x,]
            # cells outside the calibrated region hold sentinels (-inf/nan) that
            # pass the downstream `is None` filter and corrupt fusion — normalize
            # them to None here
            if not (np.isfinite(lat) and np.isfinite(lon)):
                obj.lat = None
                obj.lon = None
                continue
            obj.lat = lat
            obj.lon = lon
        return detection2d_result


class LocmapLocalizer(LocalizerBase):
    """Localizer on a calibration locmap.npz, with sub-pixel lookup and a position covariance.

    The locmap (written by the fisheye calibration tool) holds per fisheye pixel:
      x_map / y_map   latitude / longitude of the pixel's ground point (-inf off the map)
      res             metres per pixel step (local distortion)                    (optional)
      d_cal           metres to the camera's nearest calibration point            (optional)
      cam_height      lens height above the ground in metres                      (optional)
    Positions are looked up bilinearly (nearest pixel where one of the four neighbours is off the map), where
    HashLocalizer truncates to a whole pixel.

    Objects that carry a ground covariance from the network (DetectedFootprint2D.cov_g, in camera-height units
    squared) get the covariance of their ground position in m^2 (east / north axes):
      cov = cam_height^2 * cov_g      the network's own contact-point uncertainty
          + (1.8 res)^2 I             pixel quantization / labelling noise through the local distortion
          + (0.02 d_cal)^2 I          calibration error growing away from the labelled points
          + 0.3^2 I                   calibration floor
    which needs res, d_cal and cam_height in the locmap; without them cov stays None. Their footprint corners are
    localized too (corners_latlon), except for pedestrians, whose only "corner" is the head.
    """

    def __init__(self, locmap):
        """:param locmap: path of a locmap.npz, or its loaded content (a mapping with x_map and y_map)."""
        super().__init__()
        z = np.load(locmap) if isinstance(locmap, (str, bytes)) or hasattr(locmap, "__fspath__") else locmap
        self.lat_map, self.lon_map = z["x_map"], z["y_map"]
        self.h, self.w = self.lat_map.shape[:2]
        keys = set(z.keys())
        self.res = z["res"] if "res" in keys else None
        self.d_cal = z["d_cal"] if "d_cal" in keys else None
        self.cam_height = float(z["cam_height"]) if "cam_height" in keys else None

    def lookup(self, px):
        """px (N, 2) fisheye pixels -> lat (N,), lon (N,), ok (N,), nearest pixel column (N,) and row (N,).
        Pixels off the map, outside the image or non-finite have ok False and NaN lat / lon."""
        px = np.asarray(px, np.float64).reshape(-1, 2)
        n = len(px)
        lat, lon = np.full(n, np.nan), np.full(n, np.nan)
        u, v = np.zeros(n, np.int64), np.zeros(n, np.int64)
        finite = np.isfinite(px).all(1)
        x = np.where(finite, px[:, 0], -1.0)
        y = np.where(finite, px[:, 1], -1.0)
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        ok = finite & (x0 >= 0) & (y0 >= 0) & (x0 + 1 < self.w) & (y0 + 1 < self.h)
        i = np.flatnonzero(ok)
        if len(i):
            xi, yi = x0[i], y0[i]
            a, b = x[i] - xi, y[i] - yi
            wgt = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)

            def neighbours(m):
                return np.stack([m[yi, xi], m[yi, xi + 1], m[yi + 1, xi], m[yi + 1, xi + 1]], axis=1)

            la, lo = neighbours(self.lat_map), neighbours(self.lon_map)
            full = np.isfinite(la).all(1) & np.isfinite(lo).all(1)
            u[i], v[i] = np.rint(x[i]).astype(np.int64), np.rint(y[i]).astype(np.int64)
            with np.errstate(invalid="ignore"):                       # -inf * 0 where a neighbour is off the map
                lat[i] = np.where(full, (la * wgt).sum(1), self.lat_map[v[i], u[i]])
                lon[i] = np.where(full, (lo * wgt).sum(1), self.lon_map[v[i], u[i]])
        ok &= np.isfinite(lat) & np.isfinite(lon)
        lat[~ok], lon[~ok] = np.nan, np.nan
        return lat, lon, ok, u, v

    def covariance(self, cov_g, u, v):
        """2x2 ground covariance (m^2, east / north) of a contact point whose nearest pixel is (u, v), or None when
        the locmap lacks res / d_cal / cam_height."""
        if cov_g is None or self.res is None or self.d_cal is None or self.cam_height is None:
            return None
        r = float(np.nan_to_num(self.res[v, u], nan=0.1))
        d = float(np.nan_to_num(self.d_cal[v, u], nan=30.0))
        return self.cam_height ** 2 * np.asarray(cov_g, np.float64) + ((1.8 * r) ** 2 + (0.02 * d) ** 2 + 0.3 ** 2) * np.eye(2)

    def localize(self, detection2d_result):
        objs = detection2d_result.object_list
        if not objs:
            return detection2d_result
        lat, lon, ok, u, v = self.lookup([o.pixel_bottom_center for o in objs])
        for k, obj in enumerate(objs):
            if not ok[k]:
                obj.lat = None
                obj.lon = None
                continue
            obj.lat, obj.lon = float(lat[k]), float(lon[k])
            if hasattr(obj, "cov_g"):
                cov = self.covariance(obj.cov_g, u[k], v[k])
                obj.cov = cov.tolist() if cov is not None else None
            corners = getattr(obj, "corners", None)
            if corners and len(corners) == 4:
                clat, clon, cok, _, _ = self.lookup(corners)
                obj.corners_latlon = [[float(a), float(b)] for a, b in zip(clat, clon)] if cok.all() else None
        return detection2d_result
