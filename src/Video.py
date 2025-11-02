import cv2

class Video:
    # Load video
    def __init__(self, filename):
        self.vid = cv2.VideoCapture(filename)
        self.w = int(self.vid.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.vid.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = int(self.vid.get(cv2.CAP_PROP_FPS))
        self.duration = self.n_frames / self.fps
        
        # Display video summary
        print(f'Opened file "{filename}" ({self.w}x{self.h})')
        print(f'Frames: {self.n_frames} @ {self.fps} FPS \nDuration: {self.duration:.2f} secs')

        # Set initial frame
        self.current_frame = None

    # Get a particular frame from a video and convert to RGB and store frame
    # Return True when a frame is available and False otherwise
    def get_frame(self, frame_number):
        assert frame_number < self.n_frames
        
        self.vid.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        frame_read, frame = self.vid.read()
        
        assert frame_read
        self.current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.current_frame