import torch
import torchvision.transforms.functional as tvtf
from torchvision.models.detection import maskrcnn_resnet50_fpn

# Create a detector Class
class MaskRCNNDetector:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Load a pretrained ResnNet RCNN model
        self.model = maskrcnn_resnet50_fpn(weights='COCO_V1')
        self.model.to(self.device)
        self.model.eval()
        self.preprocess_image = lambda img: tvtf.to_tensor(img).unsqueeze(0)

        # Load the label file (92 labels including label 0)
        with open('coco_labels.txt') as file:
            self.class_labels = ['background'] + [line.strip() for line in file.readlines()]

        # Add a 'face' label - len(labels) is now 93
        self.class_labels.append('face')
        self.n_classes = len(self.class_labels)
        self.face_class_idx = len(self.class_labels) - 1

        # Create colours for labels
        self.colours = [((i*42+4)%240, ((i**2)*32+18)%240, ((i**3)+i*52+8)%240) for i in range(self.n_classes)]

    # Get detections of current frame
    def get_frame_detections(self, video, threshold=0.5):
        # Get detections from model
        with torch.no_grad():
            input_image = self.preprocess_image(video.current_frame).to(self.device)
            detections = self.model(input_image)[0]
            
        # Convert boxes to integer then convert detections to numpy lists
        detections['boxes'] = detections['boxes'].to(torch.int32)
        detections = {k: v.detach().cpu().numpy() for k,v in detections.items()}

        # Filter the results and store in a new dictionary
        filter_mask = detections['scores'] >= threshold
        filtered_detections = {k: v[filter_mask] for k,v in detections.items()}
        return filtered_detections