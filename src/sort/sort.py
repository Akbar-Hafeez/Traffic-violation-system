import numpy as np
from .kalman_filter import KalmanFilter

class Track:
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter()
        self.bbox = bbox
        self.id = Track.count
        Track.count += 1

    def update(self, bbox):
        self.bbox = bbox

class Sort:
    def __init__(self):
        self.tracks = []

    def update(self, detections):
        updated_tracks = []

        for det in detections:
            track = Track(det)
            updated_tracks.append(track)

        self.tracks = updated_tracks
        return [(t.bbox, t.id) for t in self.tracks]
