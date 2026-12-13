from msight_vision.msight_core import DetectionResults2DViewerNode
from msight_core.utils import get_node_config_from_args, get_default_arg_parser

def main():
    parser = get_default_arg_parser(description="Launch Detection Results 2D Viewer Node", node_class=DetectionResults2DViewerNode)
    parser.add_argument("--no-show", action='store_true', help="Do not open a window (no screen)")
    parser.add_argument("--record-dir", type=str, default=None, help="Also write the drawn images to this folder")
    parser.add_argument("--record-every", type=int, default=1, help="Write every n-th image")
    args = parser.parse_args()
    detection_node = DetectionResults2DViewerNode(
        configs=get_node_config_from_args(args),
        show=not args.no_show,
        record_dir=args.record_dir,
        record_every=args.record_every,
    )
    detection_node.spin()
