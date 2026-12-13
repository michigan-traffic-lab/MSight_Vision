import cv2
import numpy as np
def visualize_detection_result(image, detection_result, box_color=(0, 255, 0), text_color=(0, 255, 0)):
    """
    Visualize the detection result on the image.
    :param image: input image as a numpy array
    :param detection_result: DetectionResult2D instance
    :return: image with bounding boxes drawn
    """
    for obj in detection_result.object_list:
        box = obj.box
        class_id = obj.class_id
        score = obj.score
        # draw rectangle
        if len(box) == 8:  # xyxyxyxy
            box = np.array(box).reshape(4, 2)
            cv2.polylines(image, [box.astype(int)], isClosed=True, color=box_color, thickness=2)
            # put class_id and score
            cv2.putText(image, f"{class_id}:{score:.2f}", (int(box[0][0]), int(box[0][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
        else:  # xyxy
            cv2.rectangle(image, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), box_color, 2)
            # put class_id and score
            cv2.putText(image, f"{class_id}:{score:.2f}", (int(box[0]), int(box[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
        
        draw_footprint(image, obj)
        # draw bottom center point
        pixel_bottom_center = obj.pixel_bottom_center
        if pixel_bottom_center is not None:
            cv2.circle(image, (int(pixel_bottom_center[0]), int(pixel_bottom_center[1])), 3, (0, 0, 255), -1)
    return image


def draw_footprint(image, obj, color=(0, 200, 255), thickness=2):
    """
    Draw a detection's ground footprint on its image, when it has one (DetectedFootprint2D.corners): the outline of
    the 4 corners of a vehicle or two-wheeler, or a pedestrian's line from the ground contact point to the head.
    Other detections are left alone.
    :param image: image as a numpy array (drawn in place)
    :param obj: a detected object
    :return: the image
    """
    corners = getattr(obj, "corners", None)
    if not corners:
        return image
    pts = np.asarray(corners, np.float64).reshape(-1, 2).round().astype(np.int32)
    if len(pts) >= 3:
        cv2.polylines(image, [pts], True, color, thickness, cv2.LINE_AA)
    elif obj.pixel_bottom_center is not None:
        foot = tuple(int(round(v)) for v in obj.pixel_bottom_center)
        cv2.line(image, foot, tuple(int(v) for v in pts[0]), color, thickness, cv2.LINE_AA)
    return image
