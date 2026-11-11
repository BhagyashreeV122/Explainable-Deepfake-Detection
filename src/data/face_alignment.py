"""Face detection and landmark-based alignment module."""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class FaceAligner:
    """Detects faces and aligns them based on eye landmarks before cropping."""

    def __init__(self, crop_margin: float = 0.25, target_size: int = 224) -> None:
        """Initialize cascades for face and eye landmark detection.

        Args:
            crop_margin: Fractional margin around face bounding box (default 0.25).
            target_size: Target dimension for cropped output face (default 224).
        """
        self.crop_margin = crop_margin
        self.target_size = target_size

        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)

    def detect_and_align(
        self,
        image: np.ndarray,
        return_bbox: bool = False,
    ) -> Union[Optional[np.ndarray], Tuple[Optional[np.ndarray], bool, Optional[Tuple[int, int, int, int]]]]:
        """Detect the primary face, perform landmark-based alignment, and return cropped face.

        Args:
            image: Input image (BGR or RGB), uint8 array.
            return_bbox: If True, also returns (crop, is_detected, bbox).

        Returns:
            Aligned face crop (target_size, target_size, 3) or None if no face detected.
        """
        if image is None or image.size == 0:
            if return_bbox:
                return None, False, None
            return None

        H, W = image.shape[:2]
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect primary face
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(40, 40),
        )

        if len(faces) == 0:
            # More permissive retry
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=3,
                minSize=(25, 25),
            )

        if len(faces) == 0:
            if return_bbox:
                return None, False, None
            return None

        # Pick largest face
        faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        fx, fy, fw, fh = faces[0]
        detected_bbox = (fx, fy, fx + fw, fy + fh)

        # Search for eye landmarks in the upper 65% of the face region
        face_roi_gray = gray[fy : fy + int(fh * 0.65), fx : fx + fw]
        eyes = self.eye_cascade.detectMultiScale(
            face_roi_gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(max(10, int(fw * 0.1)), max(10, int(fh * 0.1))),
        )

        aligned_crop = None

        if len(eyes) >= 2:
            # Sort eyes left-to-right by x coordinate
            eyes_sorted = sorted(eyes, key=lambda b: b[0])
            e_left = eyes_sorted[0]
            e_right = eyes_sorted[-1]

            left_pt = (fx + e_left[0] + e_left[2] / 2.0, fy + e_left[1] + e_left[3] / 2.0)
            right_pt = (fx + e_right[0] + e_right[2] / 2.0, fy + e_right[1] + e_right[3] / 2.0)

            dx = right_pt[0] - left_pt[0]
            dy = right_pt[1] - left_pt[1]

            # Verify reasonable eye spacing and angle
            if dx > (fw * 0.18):
                angle = np.degrees(np.arctan2(dy, dx))
                if abs(angle) < 45.0:
                    eye_center = ((left_pt[0] + right_pt[0]) / 2.0, (left_pt[1] + right_pt[1]) / 2.0)
                    rot_mat = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
                    rotated = cv2.warpAffine(
                        image,
                        rot_mat,
                        (W, H),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT,
                    )

                    side = max(fw, fh) * (1.0 + 2.0 * self.crop_margin)
                    cx = eye_center[0]
                    cy = eye_center[1] + fh * 0.10  # offset toward face center

                    x1 = max(0, int(cx - side / 2.0))
                    y1 = max(0, int(cy - side / 2.0))
                    x2 = min(W, int(cx + side / 2.0))
                    y2 = min(H, int(cy + side / 2.0))

                    crop = rotated[y1:y2, x1:x2]
                    if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                        aligned_crop = cv2.resize(
                            crop,
                            (self.target_size, self.target_size),
                            interpolation=cv2.INTER_AREA,
                        )

        # Fallback to standard bounding box with crop_margin if eye alignment was skipped or failed
        if aligned_crop is None:
            cx = fx + fw / 2.0
            cy = fy + fh / 2.0
            side = max(fw, fh) * (1.0 + 2.0 * self.crop_margin)

            x1 = max(0, int(cx - side / 2.0))
            y1 = max(0, int(cy - side / 2.0))
            x2 = min(W, int(cx + side / 2.0))
            y2 = min(H, int(cy + side / 2.0))

            crop = image[y1:y2, x1:x2]
            if crop.size > 0 and crop.shape[0] >= 5 and crop.shape[1] >= 5:
                aligned_crop = cv2.resize(
                    crop,
                    (self.target_size, self.target_size),
                    interpolation=cv2.INTER_AREA,
                )

        if return_bbox:
            return aligned_crop, (aligned_crop is not None), detected_bbox
        return aligned_crop


def extract_face_crop(
    frame: np.ndarray,
    aligner: Optional[FaceAligner] = None,
    margin: float = 0.25,
    target_size: int = 224,
) -> Optional[np.ndarray]:
    """Convenience function to extract aligned face crop from a single frame."""
    if aligner is None:
        aligner = FaceAligner(crop_margin=margin, target_size=target_size)
    return aligner.detect_and_align(frame)


def sample_aligned_frames_from_video(
    video_path: Union[str, Path],
    num_samples: int,
    aligner: FaceAligner,
) -> List[Tuple[int, np.ndarray]]:
    """Sample evenly spaced frames and extract aligned face crops.

    Args:
        video_path: Path to MP4/video file.
        num_samples: Number of face crops to extract.
        aligner: FaceAligner instance.

    Returns:
        List of (frame_idx, aligned_face_crop_bgr).
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return []

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    # Sample across middle 80% to avoid initial/terminal transition artifacts
    start_frame = int(total_frames * 0.1)
    end_frame = int(total_frames * 0.9)
    if end_frame <= start_frame:
        start_frame, end_frame = 0, total_frames - 1

    step = max(1, (end_frame - start_frame) // max(1, num_samples))
    indices = [min(end_frame, start_frame + i * step) for i in range(num_samples)]

    extracted = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        crop = aligner.detect_and_align(frame)
        if crop is not None:
            extracted.append((idx, crop))

    cap.release()
    return extracted

