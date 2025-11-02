import cv2
import numpy as np
from tqdm import tqdm
from utils import draw_boxes

# Class to store a single detection track
class DetectionTrack:  
    def __init__(self, name, class_idx, start_frame, box):
        self.name = name
        self.class_idx = class_idx
        self.boxes = [[start_frame, box]]

    def __repr__(self):
        frame_no, box = self.boxes[0]
        return f'{self.name+",":14} {self.class_idx:2}, [{frame_no}, {box}]'

    def add_box(self, frame, box):
        self.boxes.append([frame, box])

# Class to manage all detection tracks and tracking methods
# (More methods defined in below code cells)
class Tracker:
    def __init__(self, maskrcnn_detector):
        self.tracks = []
        self.maskrcnn_detector = maskrcnn_detector
        self.class_labels = maskrcnn_detector.class_labels
        self.class_counts = [1 for i in range(self.maskrcnn_detector.n_classes)]

    # Function to calculate box center
    def box_center(self, box):
        tlx, tly, brx, bry = box
        cx = (tlx + brx) / 2
        cy = (tly + bry) / 2
        return (cx, cy)

    # Add a new track and keep count of class objects
    def add_new_track(self, class_idx, start_frame, box):
        label = self.class_labels[class_idx].title()
        new_track = DetectionTrack(f'{label}{self.class_counts[class_idx]}', class_idx, start_frame, box)
        self.tracks.append(new_track)
        self.class_counts[class_idx] += 1
        return new_track

    # Find closest point of mataching class using Euclidean distance or IOU
    def get_closest(self, box, class_idx, frame_no, threshold = 450, frame_slack = 50, use_IOU=False):
        matching_track = None
        candidate_tracks, distances = [], []
        point = self.box_center(box)
        for track in self.tracks:
            # Continue looping if class does not match
            if track.class_idx != class_idx: continue
            
            last_frame, last_box = track.boxes[-1]
            # Check if a detection is already registered for this frame
            # of if the frame gap is too large
            frame_diff = frame_no - last_frame
            if frame_diff == 0 or frame_diff > frame_slack: continue

            if use_IOU:
                score = calculate_iou(box, last_box)
            else:
                tx, ty = self.box_center(last_box)
                px, py = point
                score = np.linalg.norm([px-tx, py-ty])
                
            candidate_tracks.append(track)
            distances.append(score)

        # Check if the closest is a match and if so append it
        if len(distances) > 0:
            if use_IOU:
                closest_idx = distances.index(max(distances))
                if distances[closest_idx] >= 0.1:
                    return candidate_tracks[closest_idx]
            else:
                closest_idx = distances.index(min(distances))
                if distances[closest_idx] <= threshold:
                    return candidate_tracks[closest_idx]
        return None

    # Perform detection and tracking on video
    def track_video(self, video, time_interval, threshold, use_IOU, detect_faces=False, face_detector=None, 
                    show_images=False, img_width=600, evaluate=False, save_video=False, outfile_name=None, output_scale=1.0):
        self.video = video
        self.frame_step = int(video.fps * time_interval)
        frame_indices = [i for i in range(0, video.n_frames, self.frame_step)]
        if save_video:
            out_buffer = self.get_video_writer(video, outfile_name, output_scale)
        if evaluate:
            self.metrics = []
        
        for frame_no in tqdm(frame_indices):
            frame = video.get_frame(frame_no)
            detections = self.maskrcnn_detector.get_frame_detections(video, threshold=threshold)
            box_img = self.process_frame(video, frame, frame_no, detections, use_IOU, detect_faces, face_detector)

            if show_images:
                display_image(box_img, img_width)
            if save_video:
                out_buffer.write(cv2.cvtColor(box_img, cv2.COLOR_RGB2BGR))
            if evaluate: # Get evaluation metrics and add to the metrics list
                metric_scores = self.calculate_metrics(detections, frame_no)
                if len(metric_scores):
                    self.metrics.append(metric_scores)

        if save_video:
            out_buffer.release()    
        # Save the last frame
        self.final_frame_no = frame_no
        self.final_box_img = box_img

    # Perform detection and overlay on a frame
    def process_frame(self, video, frame, frame_no, detections, use_IOU, detect_faces=False, face_detector=None):
        if detect_faces:
            face_detections = face_detector.all_model_detections(frame)['average']
            self.append_face_detections(detections, face_detections, video.h, video.w)
        
        tracks_in_frame = self.point_tracking(detections, frame_no, use_IOU=use_IOU)   
        box_img = draw_boxes(frame, detections, self.maskrcnn_detector.class_labels, 
                            self.maskrcnn_detector.colours, tracks=tracks_in_frame)
        return box_img

    # Given a detection point find associated track or create a new track
    def point_tracking(self, detections, frame_no, use_IOU=True):
        tracks_in_frame = []
        for box, class_idx in zip(detections['boxes'], detections['labels']):
            closest_track = self.get_closest(box, class_idx, frame_no, use_IOU=use_IOU)
            if closest_track != None:
                closest_track.add_box(frame_no, box)
                tracks_in_frame.append(closest_track)
            else:
                # Create a new track
                new_track = self.add_new_track(class_idx, frame_no, box)
                tracks_in_frame.append(new_track)
        return tracks_in_frame

    # Add face detections to the detections dictionary
    def append_face_detections(self, detections, face_detections, h, w):
        boxes, class_idx = face_detections
        if len(boxes):
            detections['boxes'] = np.append(detections['boxes'], [boxes], axis=0)
            detections['labels'] = np.append(detections['labels'], [class_idx], axis=0)
            detections['scores'] = np.append(detections['scores'], [1], axis=0)
            detections['masks'] = np.append(detections['masks'], np.zeros((1,1,h,w)), axis=0)

    # Remove tracks with a small number of detections
    def filter_tracks(self, tolerance=15):
        min_detections = int(tolerance // self.frame_step)
        remaining_tracks = []
        for track in self.tracks:
            if len(track.boxes) > min_detections:
                remaining_tracks.append(track)
        self.filtered_tracks = remaining_tracks
        return self.filtered_tracks

    # Print summary of all tracks or filtered tracks
    def summary(self, filtered=False):
        if filtered:
            tracks = self.filtered_tracks
            print(f'{len(tracks)} tracks ({len(self.tracks)} before filter)')
        else:
            tracks = self.tracks
            print(f'{len(tracks)} tracks')
            
        for track in tracks:
            print(f'{track}, {len(track.boxes)} frames')

    # Create a video writer
    def get_video_writer(self, video, outfile_name, output_scale=1.0):
        output_width = int(video.w * output_scale)
        output_height = int(video.h * output_scale)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_buffer = cv2.VideoWriter(outfile_name, fourcc, video.fps, (output_width, output_height))

        return out_buffer