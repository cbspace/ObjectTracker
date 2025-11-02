import cv2

# Draw bounding boxes
def draw_boxes(image, detections, class_labels, class_colours, thickness=3, show_labels=True, tracks=[], font_scale=2.4):
    image = image.copy()

    for i, (box, class_idx) in enumerate(zip(detections['boxes'], detections['labels'])):
        if not len(box): continue
        cv2.rectangle(image, (box[0],box[1]), (box[2],box[3]), class_colours[class_idx], thickness)
        if show_labels:
            if len(tracks):
                class_text = tracks[i].name
            else:
                class_text = class_labels[class_idx].title()
            rect_w = int(10 * font_scale * len(class_text))
            rect_h = int(12 * font_scale + 1)
            cv2.rectangle(image, 
                          (box[0] + rect_w, box[1] - rect_h), 
                          (box[0] - round(thickness/2), box[1]), 
                          class_colours[class_idx], thickness=-1) 
            cv2.putText(image, class_text, (box[0],box[1]), 
                        fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=font_scale, 
                        color=(255,)*3, thickness=2)
    return image

# Calculate IOU score for boxes in TLBR format
def calculate_iou(a, b):
    tlx = np.maximum(a[0], b[0])
    tly = np.maximum(a[1], b[1])
    brx = np.minimum(a[2], b[2])
    bry = np.minimum(a[3], b[3])
    intersect = np.maximum((brx-tlx) * (bry-tly), 0)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersect
    return intersect/union if union > 0 else 0.0