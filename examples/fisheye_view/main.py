## python main.py -c config.yaml
from msight_vision.utils import ImageRetriever
from msight_vision import MergedDetector, LocmapLocalizer, MultiCamFootprintFuser, GeoTracker
from msight_base import Frame
import argparse
from pathlib import Path
import cv2
import torch
from utils import plot_2d_detection_results, plot_footprints, is_number
import yaml
from msight_base.visualizer import Visualizer

argparser = argparse.ArgumentParser(description="fisheye view (footprint) perception example")
argparser.add_argument("-c", "--config", type=Path, required=True, help="config file path")
argparser.add_argument("--save", type=Path, default=None, help="write the visualization to this video instead of showing it")
args = argparser.parse_args()

with open(args.config, "r") as f:
    config = yaml.safe_load(f)

### image directory###
img_dir = Path(config["data_path"])
img_retriever = ImageRetriever(img_dir=img_dir, sensor_list=list(config["loc_maps"].keys()))

### device
device = "cuda" if torch.cuda.is_available() else "cpu"

### initialize detector
detector = MergedDetector(model_config=config['model_config'], device=device)

### initialize localizer
loc_maps_path = config["loc_maps"]
localizers = {key: LocmapLocalizer(item) for key, item in loc_maps_path.items()}

### initialize fuser
fuser = MultiCamFootprintFuser(loc_maps_path, min_score=config['fuser_config']['min_score'], **config['fuser_config']['params'])

### initialize tracker
tracker = GeoTracker(**config['tracker_config'])

### initialize visualizer
visualizer = Visualizer("../fullstack/basemap_configs/mcity.png")
video = None

step = 0
while True:
    img_buff = img_retriever.get_image()
    if img_buff is None:
        break

    ## detection
    detection_buffer = {}
    for sensor_name in img_buff.keys():
        img = img_buff[sensor_name]["image"]
        result = detector.detect(img, img_buff[sensor_name]["timestamp"], "fisheye", sensor_name)
        detection_buffer[sensor_name] = result
    #print(f"Detection result: {detection_buffer}")

    ## localization
    for sensor_name, detection_result in detection_buffer.items():
        localizer = localizers[sensor_name]
        localizer.localize(detection_result)

    ## remove those objects that are not localized (obj.lat isn't a number like None, inf, -inf)
    for sensor_name, detection_result in detection_buffer.items():
        detection_result.object_list = [obj for obj in detection_result.object_list if is_number(obj.lat) and is_number(obj.lon)]

    ## fusion
    fusion_result = fuser.fuse(detection_buffer)
    # print(fusion_result)

    ## tracking (the fuser already gives speed and heading, so there is no state estimation step)
    timestamp = max(detection_result.timestamp for detection_result in detection_buffer.values())
    result = tracker.track(fusion_result, timestamp=timestamp)

    ## visualization
    # creating frame
    result_frame = Frame(step)
    for obj in result:
        result_frame.add_object(obj)
    vis_img = visualizer.render(result_frame , with_traj=True)
    vis_img = plot_footprints(visualizer, vis_img, result)
    detection2d_results_img = plot_2d_detection_results(img_buff, detection_buffer, grid_size=(1, 2), size=(1920, 720))
    if args.save is None:
        cv2.imshow("Visualization", vis_img)
        cv2.imshow("Detection Results", detection2d_results_img)
        key = cv2.waitKey(100)
    else:
        canvas = cv2.hconcat([detection2d_results_img, cv2.resize(vis_img, (720, 720))])
        if video is None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            video = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), 10, (canvas.shape[1], canvas.shape[0]))
        video.write(canvas)

    step += 1

if video is not None:
    video.release()
cv2.destroyAllWindows()
