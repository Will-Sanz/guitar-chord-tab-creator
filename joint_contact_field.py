"""Research-only fixed-field fallback for the joint/contact transfer model."""
import cv2
import numpy as np
from chord_geometry import semantic_features,transform_points
from finger_fret_pose import letterbox
from joint_contact_model import Predictor


class FieldPredictor(Predictor):
    FIELD_POLICY='Assisted crop when usable; otherwise the existing hand field. Finite geometry is not verified hand presence or contact.'

    def features(self,rgb,detector):
        features,available=super().features(rgb,detector)
        if available:return features,available
        if np.ptp(rgb)==0:return np.zeros(81,np.float32),False
        canvas,matrix=letterbox(rgb);xy,contact=self.predict(canvas)
        native=transform_points(xy[:,:2],cv2.invertAffineTransform(matrix));base=semantic_features(native,rgb)
        available=bool(base[-1])
        return np.r_[base[:75],contact,available].astype(np.float32),available
