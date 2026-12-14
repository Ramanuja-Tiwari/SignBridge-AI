
import cv2
import numpy as np
import mediapipe as mp


class LandmarkExtractor:

    POSE_POINTS = 25
    HAND_POINTS = 21
    FEATURE_SIZE = 134

    def __init__(self):

        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    @staticmethod
    def empty_landmarks(number_of_points):

        return np.full(
            (number_of_points, 2),
            np.nan,
            dtype=np.float32
        )

    @staticmethod
    def landmarks_to_array(landmarks, number_of_points):

        return np.array(
            [
                [point.x, point.y]
                for point in landmarks.landmark[:number_of_points]
            ],
            dtype=np.float32
        )

    def extract(self, frame, draw=False):

        # Convert OpenCV BGR image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb_frame.flags.writeable = False

        pose_results = self.pose.process(rgb_frame)
        hand_results = self.hands.process(rgb_frame)

        # Initialize missing landmarks
        pose_points = self.empty_landmarks(
            self.POSE_POINTS
        )

        left_hand = self.empty_landmarks(
            self.HAND_POINTS
        )

        right_hand = self.empty_landmarks(
            self.HAND_POINTS
        )

        # Extract pose landmarks
        if pose_results.pose_landmarks:

            pose_points = self.landmarks_to_array(
                pose_results.pose_landmarks,
                self.POSE_POINTS
            )

        detected_hands = []

        # Extract detected hand landmarks
        if hand_results.multi_hand_landmarks:

            for hand_landmarks in hand_results.multi_hand_landmarks:

                points = self.landmarks_to_array(
                    hand_landmarks,
                    self.HAND_POINTS
                )

                detected_hands.append(points)

        # Assign hands using body wrist positions
        if len(detected_hands) == 1:

            hand = detected_hands[0]

            if not np.isnan(pose_points[[15, 16]]).any():

                left_wrist = pose_points[15]
                right_wrist = pose_points[16]

                left_distance = np.linalg.norm(
                    hand[0] - left_wrist
                )

                right_distance = np.linalg.norm(
                    hand[0] - right_wrist
                )

                if left_distance <= right_distance:
                    left_hand = hand
                else:
                    right_hand = hand

            elif hand_results.multi_handedness:

                label = (
                    hand_results.multi_handedness[0]
                    .classification[0].label
                )

                # MediaPipe handedness assumes mirrored input.
                # Our raw camera frames are not mirrored.
                if label == "Right":
                    left_hand = hand
                else:
                    right_hand = hand

        elif len(detected_hands) == 2:

            hand1, hand2 = detected_hands

            if not np.isnan(pose_points[[15, 16]]).any():

                left_wrist = pose_points[15]
                right_wrist = pose_points[16]

                assignment1 = (
                    np.linalg.norm(hand1[0] - left_wrist)
                    + np.linalg.norm(hand2[0] - right_wrist)
                )

                assignment2 = (
                    np.linalg.norm(hand2[0] - left_wrist)
                    + np.linalg.norm(hand1[0] - right_wrist)
                )

                if assignment1 <= assignment2:
                    left_hand = hand1
                    right_hand = hand2
                else:
                    left_hand = hand2
                    right_hand = hand1

            else:

                # Fall back to MediaPipe handedness
                if hand_results.multi_handedness:

                    for points, handedness in zip(
                        detected_hands,
                        hand_results.multi_handedness
                    ):

                        label = handedness.classification[0].label

                        if label == "Right":
                            left_hand = points
                        else:
                            right_hand = points

        # Combine landmarks in INCLUDE feature order
        features = np.concatenate(
            [
                pose_points.flatten(),
                left_hand.flatten(),
                right_hand.flatten()
            ]
        ).astype(np.float32)

        assert features.shape == (self.FEATURE_SIZE,)

        # Draw landmarks for debugging
        if draw:

            if pose_results.pose_landmarks:

                self.mp_drawing.draw_landmarks(
                    frame,
                    pose_results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS
                )

            if hand_results.multi_hand_landmarks:

                for hand_landmarks in hand_results.multi_hand_landmarks:

                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

        return {
            "features": features,
            "pose": pose_points,
            "left_hand": left_hand,
            "right_hand": right_hand,
            "pose_detected": pose_results.pose_landmarks is not None,
            "hands_detected": len(detected_hands),
            "frame": frame
        }

    def close(self):

        self.pose.close()
        self.hands.close()
