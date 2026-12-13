## python replay_source.py -n replay -pt images -sn replay --input gs_mcity_1=data/... gs_mcity_2=data/... --speed 0.15
"""Source node that replays recorded camera frames as ImageData, each with its capture time and its camera's name.

Frames of all cameras go out in capture-time order, paced at --speed times real time (0: as fast as possible).
The node stops at the end of the recording.
"""
import time

from msight_core.data import ImageData
from msight_core.nodes import NodeConfig, SourceNode
from msight_core.utils import get_default_arg_parser, get_node_config_from_args

import sources


class RecordingReplaySourceNode(SourceNode):
    default_configs = NodeConfig(publish_topic_data_type=ImageData)

    def __init__(self, configs, folders, start=None, duration=None, speed=1.0, jpeg_quality=None):
        super().__init__(configs)
        end = None if start is None or duration is None else start + duration
        self.frames = sources.merged(folders, start, end)
        self.speed, self.jpeg_quality = speed, jpeg_quality
        self.first_ts, self.t0, self.count = None, None, 0

    def get_data(self):
        try:
            ts, sensor, img = next(self.frames)
        except StopIteration:
            self.logger.info(f"End of the recording after {self.count} frames")
            raise SystemExit(0)
        if self.first_ts is None:
            self.first_ts, self.t0 = ts, time.time()
        if self.speed > 0:
            time.sleep(max(0.0, self.t0 + (ts - self.first_ts) / self.speed - time.time()))
        self.count += 1
        # raw pixels unless a JPEG quality is given: the detector then sees exactly the recorded frame
        return ImageData.from_ndarray(img, sensor, capture_timestamp=ts, creation_timestamp=time.time(),
                                      is_encoded=self.jpeg_quality is not None,
                                      **({} if self.jpeg_quality is None else {"jpeg_quality": self.jpeg_quality}))


def main():
    parser = get_default_arg_parser(description="Replay recorded camera frames", node_class=RecordingReplaySourceNode)
    parser.add_argument("--input", "-i", nargs="+", required=True, metavar="SENSOR=FOLDER")
    parser.add_argument("--start", type=float, help="first capture time (epoch s)")
    parser.add_argument("--duration", type=float, help="seconds from --start")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed relative to real time; 0: no pacing")
    parser.add_argument("--jpeg-quality", type=int, help="send JPEG of this quality instead of raw pixels")
    parser.add_argument("--wait", "-w", type=float, default=0, help="seconds to wait before the first frame")
    args = parser.parse_args()
    node = RecordingReplaySourceNode(get_node_config_from_args(args), dict(i.split("=", 1) for i in args.input),
                                     args.start, args.duration, args.speed, args.jpeg_quality)
    time.sleep(args.wait)
    node.spin()


if __name__ == "__main__":
    main()
