"""Drawing for the fisheye pipeline example: detections on the fisheye frames, tracks on a ground-plane panel."""
import cv2
import numpy as np

FAMILY_COLOR = {"vehicle": (80, 220, 80), "pedestrian": (60, 60, 255), "two_wheeler": (255, 160, 40)}   # BGR
GT_COLOR = (255, 255, 255)


def id_color(i):
    """A stable, well separated colour per track id."""
    h = (int(i) * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def draw_detections(img, result, title, size):
    """The fisheye frame with every detection's footprint (vehicles), feet-head line (pedestrians) and contact point."""
    out = img.copy()
    for o in result.object_list if result is not None else []:
        c = FAMILY_COLOR.get(getattr(o, "family", None), (200, 200, 200))
        corners = getattr(o, "corners", None)
        p = tuple(int(round(v)) for v in o.pixel_bottom_center)
        if corners and len(corners) == 4:
            cv2.polylines(out, [np.int32(np.round(corners))], True, c, 2, cv2.LINE_AA)
        elif corners:
            cv2.line(out, p, tuple(int(round(v)) for v in corners[0]), c, 2, cv2.LINE_AA)
        cv2.circle(out, p, 3, (0, 255, 255), -1, cv2.LINE_AA)
    out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    n = len(result.object_list) if result is not None else 0
    cv2.putText(out, f"{title}: {n} detections", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class GroundPanel:
    """A north-up map of the site in east / north metres: camera positions, fused objects with their track id and
    1-sigma ellipse, each track's recent trail, and optional ground-truth positions."""

    def __init__(self, frame, cameras, size=720, radius_m=60.0, trail_s=6.0):
        self.frame, self.size, self.radius, self.trail_s = frame, size, radius_m, trail_s
        self.cameras = {s: frame.to_enu(*latlon) for s, latlon in cameras.items()}
        self.trails = {}                        # track id -> [(t, east, north)]

    def px(self, en):
        s = self.size / (2 * self.radius)
        return int(round(self.size / 2 + en[0] * s)), int(round(self.size / 2 - en[1] * s))

    def render(self, now, tracked, gt=()):
        """tracked: RoadUserPoints with traj_id; gt: [(label, lat, lon)]."""
        img = np.full((self.size, self.size, 3), 28, np.uint8)
        for r in range(20, int(self.radius) + 1, 20):               # range rings around the site origin
            cv2.circle(img, self.px((0, 0)), int(r * self.size / (2 * self.radius)), (60, 60, 60), 1, cv2.LINE_AA)
            cv2.putText(img, f"{r} m", (self.px((0, r))[0] + 4, self.px((0, r))[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (110, 110, 110), 1, cv2.LINE_AA)
        for s, en in self.cameras.items():
            x, y = self.px(en)
            cv2.drawMarker(img, (x, y), (0, 200, 255), cv2.MARKER_TRIANGLE_UP, 12, 2, cv2.LINE_AA)
            cv2.putText(img, s, (x + 8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
        for p in tracked:
            self.trails.setdefault(p.traj_id, []).append((now, *self.frame.to_enu(p.x, p.y)))
        self.trails = {k: [q for q in v if now - q[0] <= self.trail_s] for k, v in self.trails.items()}
        self.trails = {k: v for k, v in self.trails.items() if v}
        for tid, trail in self.trails.items():
            pts = np.int32([self.px(q[1:]) for q in trail])
            cv2.polylines(img, [pts], False, id_color(tid), 1, cv2.LINE_AA)
        for p in tracked:
            en = self.frame.to_enu(p.x, p.y)
            c = id_color(p.traj_id)
            vru = int(p.category) != 0
            if p.position_cov is not None:
                w, v = np.linalg.eigh(np.asarray(p.position_cov, float))
                ax = tuple(int(max(1, round(np.sqrt(max(e, 0)) * self.size / (2 * self.radius)))) for e in w[::-1])
                ang = -np.degrees(np.arctan2(v[1, 1], v[0, 1]))
                cv2.ellipse(img, self.px(en), ax, ang, 0, 360, c, 1, cv2.LINE_AA)
            if vru:
                cv2.drawMarker(img, self.px(en), c, cv2.MARKER_DIAMOND, 9, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, self.px(en), 4, c, -1, cv2.LINE_AA)
            cv2.putText(img, str(p.traj_id), (self.px(en)[0] + 6, self.px(en)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1,
                        cv2.LINE_AA)
        for label, lat, lon in gt:
            x, y = self.px(self.frame.to_enu(lat, lon))
            cv2.drawMarker(img, (x, y), GT_COLOR, cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
            cv2.putText(img, label, (x + 8, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(img, f"tracks: {len(tracked)}   circle = vehicle, diamond = VRU, cross = RTK ground truth",
                    (10, self.size - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, "N", (self.size - 24, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        return img
