# Library Imports
from Video import Video
from MaskRCNNDetector import MaskRCNNDetector
from Tracker import Tracker

# Create a video object
video = Video('../videos/video.mp4')

# Create a Mask R-CNN Detector
maskrcnn = MaskRCNNDetector(threshold=0.8)

# Create a Tracker, track video and save to video file
time_interval = 1/60
threshold = maskrcnn.threshold
use_IOU = False
detect_faces = False
show_images = False
img_width = 250
evaluate = False
save_video = True
outfile_name = '../videos/outputs/video_out.mp4'

tracker = Tracker(maskrcnn)
tracker.track_video(video, time_interval, threshold, use_IOU, detect_faces, None, show_images, img_width, evaluate, save_video, outfile_name)
tracker.summary()

# Filter out the short detection tracks
tracker.filter_tracks()
tracker.summary(filtered=True)