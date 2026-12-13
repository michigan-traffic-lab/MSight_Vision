## python track_recorder.py -n recorder -st tracked --out out/live/tracks.csv
"""Sink node that writes every received RoadUserListData to a CSV (one row per road user) and a timing CSV
(one row per message: capture time, number of road users, seconds from the source's send time... to arrival)."""
import time
from pathlib import Path

from msight_core.nodes import SinkNode
from msight_core.utils import get_default_arg_parser, get_node_config_from_args


class TrackRecorderSinkNode(SinkNode):
    def __init__(self, configs, out):
        super().__init__(configs)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.rows = open(out, "w", buffering=1)
        self.rows.write("track_id,t,lat,lon,category,confidence,speed_mps,heading_deg,source_sensor,fuser_id\n")
        self.timing = open(out.with_name(out.stem + "_timing.csv"), "w", buffering=1)
        self.timing.write("t,road_users,received_at\n")

    def on_message(self, data):
        now = time.time()
        ts = float(data.capture_timestamp)
        users = data.road_user_list
        self.timing.write(f"{ts!r},{len(users)},{now!r}\n")
        for p in users:
            self.rows.write(f"{p.traj_id},{ts!r},{float(p.x)!r},{float(p.y)!r},{int(p.category)},{p.confidence:.3f},"
                            f"{'' if p.speed is None else format(p.speed, '.2f')},"
                            f"{'' if p.heading is None else format(p.heading, '.1f')},"
                            f"{getattr(p, 'source_sensor', None) or ''},"
                            f"{'' if getattr(p, 'fuser_id', None) is None else p.fuser_id}\n")


def main():
    parser = get_default_arg_parser(description="Record road user lists to CSV", node_class=TrackRecorderSinkNode)
    parser.add_argument("--out", "-o", required=True, help="CSV to write")
    args = parser.parse_args()
    TrackRecorderSinkNode(get_node_config_from_args(args), args.out).spin()


if __name__ == "__main__":
    main()
