"""Source node that replays a fisheye recording as normal cameras: each frame is one upright view of its fisheye
camera (see make_normal_cameras.py), published under the camera's name."""
import json
from pathlib import Path

from replay_source import RecordingReplaySourceNode

from make_normal_cameras import FISHEYE_SITE, view_camera


class ViewCameraReplaySourceNode(RecordingReplaySourceNode):
    def __init__(self, configs, folders, site_normal="site_normal/site.json", **kwargs):
        super().__init__(configs, folders, **kwargs)
        views = json.loads(Path(site_normal).read_text(encoding="utf-8"))["fisheye_views"]
        fisheye = json.loads(FISHEYE_SITE.read_text(encoding="utf-8"))["cameras"]
        vcs = {s: view_camera(FISHEYE_SITE.parent / fisheye[s]["model"], views[s]) for s in folders}
        self.frames = ((ts, s, vcs[s].render(img)) for ts, s, img in self.frames)
