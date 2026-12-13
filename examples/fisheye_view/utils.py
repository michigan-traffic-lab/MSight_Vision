import cv2
import numpy as np
from msight_vision.utils.vis import draw_footprint

def build_image_grid(images, grid_size, size=(1280, 960)):
    """
    Build a grid of images.
    :param images: list of images
    :param grid_size: size of the grid (rows, cols)
    :return: grid image
    """
    rows, cols = grid_size
    grid_img = cv2.vconcat([cv2.hconcat(images[i * cols:(i + 1) * cols]) for i in range(rows)])
    # Resize the grid image to the specified size
    grid_img = cv2.resize(grid_img, size)
    return grid_img

def plot_2d_detection_results(img_buffer, detection_buffer, grid_size=(1, 2), size=(1920, 720)):
    """
    Plot 2D detection results on images: each detection's box and score, its ground footprint
    (4 corners; a pedestrian's foot-to-head line) and its ground contact point.
    :param img_buffer: image buffer
    :param detection_buffer: detection buffer
    :param grid_size: size of the grid (rows, cols)
    :return: grid image
    """
    images = []
    for sensor_name in img_buffer.keys():
        img = img_buffer[sensor_name]["image"]
        for detected_object in detection_buffer[sensor_name].object_list:
            box = detected_object.box
            class_id = detected_object.class_id
            score = detected_object.score
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
            cv2.putText(img, f"ID: {class_id}, Score: {score:.2f}", (int(box[0]), int(box[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            draw_footprint(img, detected_object)
            foot = tuple(int(round(v)) for v in detected_object.pixel_bottom_center)
            cv2.circle(img, foot, 4, (0, 0, 255), -1)
        images.append(img)

    # Build a grid of images and display it
    grid_img = build_image_grid(images, grid_size, size=size)
    return grid_img

def plot_footprints(visualizer, vis_img, road_users, color=(255, 255, 255)):
    """
    Draw the road users' ground footprints on the visualizer's map: RoadUserPoint.footprint, the 4 [lat, lon] corners
    (they sit on the road user's position).
    """
    for obj in road_users:
        corners = getattr(obj, "footprint", None)
        if corners and len(corners) == 4:
            visualizer.draw_polygon(vis_img, np.asarray(corners, np.float64), color, thickness=1)
    return vis_img

def is_number(val):
    return isinstance(val, (int, float, np.number)) and np.isfinite(val)
