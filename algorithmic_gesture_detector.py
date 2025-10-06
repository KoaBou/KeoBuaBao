import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, List
from enum import Enum

class GestureType(Enum):
    ROCK = "Rock"
    PAPER = "Paper"
    SCISSORS = "Scissors"
    UNKNOWN = "Unknown"

class AlgorithmicGestureDetector:
    """
    Detect Rock-Paper-Scissors gestures using pure algorithmic approach
    based on MediaPipe hand landmarks analysis
    """
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        
        # Hand landmark indices (MediaPipe hand model)
        self.THUMB_TIP = 4
        self.THUMB_IP = 3
        self.THUMB_MCP = 2
        
        self.INDEX_TIP = 8
        self.INDEX_PIP = 6
        self.INDEX_MCP = 5
        
        self.MIDDLE_TIP = 12
        self.MIDDLE_PIP = 10
        self.MIDDLE_MCP = 9
        
        self.RING_TIP = 16
        self.RING_PIP = 14
        self.RING_MCP = 13
        
        self.PINKY_TIP = 20
        self.PINKY_PIP = 18
        self.PINKY_MCP = 17
        
        self.WRIST = 0
        
        # Thresholds for gesture detection
        self.FINGER_EXTENDED_THRESHOLD = 0.02  # Ngưỡng để xác định ngón tay có duỗi thẳng không
        self.THUMB_EXTENDED_THRESHOLD = 0.03
    
    def detect_gesture(self, landmarks) -> Tuple[GestureType, float]:
        """
        Detect gesture from hand landmarks
        Returns: (gesture_type, confidence_score)
        """
        if not landmarks:
            return GestureType.UNKNOWN, 0.0
        
        # Convert landmarks to numpy array for easier calculation
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
        
        # Analyze each finger state
        finger_states = self._analyze_finger_states(points)
        
        # Determine gesture based on finger states
        gesture, confidence = self._classify_gesture(finger_states)
        
        return gesture, confidence
    
    def _analyze_finger_states(self, points: np.ndarray) -> dict:
        """
        Analyze the state of each finger (extended or folded)
        """
        finger_states = {
            'thumb': self._is_thumb_extended(points),
            'index': self._is_finger_extended(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP),
            'middle': self._is_finger_extended(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP),
            'ring': self._is_finger_extended(points, self.RING_TIP, self.RING_PIP, self.RING_MCP),
            'pinky': self._is_finger_extended(points, self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP)
        }
        
        return finger_states
    
    def _is_finger_extended(self, points: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        """
        Check if a finger is extended by comparing tip position with joints
        """
        tip = points[tip_idx]
        pip = points[pip_idx]
        mcp = points[mcp_idx]
        wrist = points[self.WRIST]
        
        # Calculate distances from wrist
        tip_dist = np.linalg.norm(tip[:2] - wrist[:2])
        pip_dist = np.linalg.norm(pip[:2] - wrist[:2])
        mcp_dist = np.linalg.norm(mcp[:2] - wrist[:2])
        
        # Finger is extended if tip is farther from wrist than PIP and MCP
        # and the progression is tip > pip > mcp in terms of distance from wrist
        return (tip_dist > pip_dist + self.FINGER_EXTENDED_THRESHOLD and 
                pip_dist > mcp_dist - self.FINGER_EXTENDED_THRESHOLD)
    
    def _is_thumb_extended(self, points: np.ndarray) -> bool:
        """
        Check if thumb is extended (special case due to thumb orientation)
        """
        thumb_tip = points[self.THUMB_TIP]
        thumb_ip = points[self.THUMB_IP]
        thumb_mcp = points[self.THUMB_MCP]
        wrist = points[self.WRIST]
        
        # For thumb, we check both distance from wrist and relative position
        tip_dist = np.linalg.norm(thumb_tip[:2] - wrist[:2])
        mcp_dist = np.linalg.norm(thumb_mcp[:2] - wrist[:2])
        
        # Also check if thumb tip is away from other fingers (not hidden)
        index_mcp = points[self.INDEX_MCP]
        thumb_to_index_dist = np.linalg.norm(thumb_tip[:2] - index_mcp[:2])
        
        return (tip_dist > mcp_dist + self.THUMB_EXTENDED_THRESHOLD and 
                thumb_to_index_dist > self.THUMB_EXTENDED_THRESHOLD)
    
    def _classify_gesture(self, finger_states: dict) -> Tuple[GestureType, float]:
        """
        Classify gesture based on finger states
        """
        extended_fingers = sum(finger_states.values())
        
        # Rock: All fingers folded (fist)
        if extended_fingers == 0:
            confidence = 0.95
            return GestureType.ROCK, confidence
        
        # Paper: All fingers extended
        elif extended_fingers == 5:
            confidence = 0.95
            return GestureType.PAPER, confidence
        
        # Scissors: Only index and middle fingers extended
        elif (extended_fingers == 2 and 
              finger_states['index'] and 
              finger_states['middle'] and
              not finger_states['thumb'] and
              not finger_states['ring'] and
              not finger_states['pinky']):
            confidence = 0.95
            return GestureType.SCISSORS, confidence
        
        # Alternative Scissors: Index and middle extended, thumb might be up
        elif (extended_fingers >= 2 and 
              finger_states['index'] and 
              finger_states['middle'] and
              not finger_states['ring'] and
              not finger_states['pinky']):
            confidence = 0.80
            return GestureType.SCISSORS, confidence
        
        # Paper with some fingers slightly bent
        elif extended_fingers >= 4:
            confidence = 0.70
            return GestureType.PAPER, confidence
        
        # Rock with some fingers slightly extended
        elif extended_fingers <= 1:
            confidence = 0.70
            return GestureType.ROCK, confidence
        
        # Unknown gesture
        else:
            return GestureType.UNKNOWN, 0.0
    
    def get_gesture_details(self, landmarks) -> dict:
        """
        Get detailed information about gesture detection for debugging
        """
        if not landmarks:
            return {}
        
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
        finger_states = self._analyze_finger_states(points)
        gesture, confidence = self._classify_gesture(finger_states)
        
        return {
            'gesture': gesture.value,
            'confidence': confidence,
            'finger_states': finger_states,
            'extended_count': sum(finger_states.values()),
            'details': {
                'thumb_extended': finger_states['thumb'],
                'index_extended': finger_states['index'],
                'middle_extended': finger_states['middle'],
                'ring_extended': finger_states['ring'],
                'pinky_extended': finger_states['pinky']
            }
        }

class EnhancedAlgorithmicDetector(AlgorithmicGestureDetector):
    """
    Enhanced version with additional rules and better accuracy
    """
    
    def __init__(self):
        super().__init__()
        # More sophisticated thresholds
        self.FINGER_CURL_THRESHOLD = 0.015
        self.THUMB_ABDUCTION_THRESHOLD = 0.04
        
    def _is_finger_curled(self, points: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        """
        Advanced curl detection using angle analysis
        """
        tip = points[tip_idx]
        pip = points[pip_idx]
        mcp = points[mcp_idx]
        
        # Vector from MCP to PIP
        vec1 = pip - mcp
        # Vector from PIP to TIP
        vec2 = tip - pip
        
        # Calculate angle between vectors
        cos_angle = np.dot(vec1[:2], vec2[:2]) / (np.linalg.norm(vec1[:2]) * np.linalg.norm(vec2[:2]) + 1e-8)
        angle = np.arccos(np.clip(cos_angle, -1, 1))
        
        # If angle is small, finger is straight; if large, finger is curled
        return angle > np.pi * 0.3  # 54 degrees threshold
    
    def _analyze_finger_states(self, points: np.ndarray) -> dict:
        """
        Enhanced finger state analysis using both distance and curl
        """
        finger_states = {
            'thumb': self._is_thumb_extended(points),
            'index': self._is_finger_extended(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP) and 
                    not self._is_finger_curled(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP),
            'middle': self._is_finger_extended(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP) and
                     not self._is_finger_curled(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP),
            'ring': self._is_finger_extended(points, self.RING_TIP, self.RING_PIP, self.RING_MCP) and
                   not self._is_finger_curled(points, self.RING_TIP, self.RING_PIP, self.RING_MCP),
            'pinky': self._is_finger_extended(points, self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP) and
                    not self._is_finger_curled(points, self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP)
        }
        
        return finger_states