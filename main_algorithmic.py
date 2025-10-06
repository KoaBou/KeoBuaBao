import cv2
import numpy as np
import mediapipe as mp
import time
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
from enum import Enum
from algorithmic_gesture_detector import AlgorithmicGestureDetector, EnhancedAlgorithmicDetector, GestureType

class GameChoice(Enum):
    ROCK = "Rock"
    PAPER = "Paper" 
    SCISSORS = "Scissors"

@dataclass
class GameConfig:
    """Cấu hình game"""
    camera_index: int = 0
    confidence_threshold: float = 0.5
    countdown_time: int = 3
    result_display_time: int = 3
    use_enhanced_detector: bool = True  # Sử dụng enhanced detector
    
class HandDetector:
    """Class để detect hand landmarks"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.7
        )
    
    def detect_hands(self, image: np.ndarray) -> List[Dict]:
        """Detect tất cả bàn tay và trả về landmarks"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        hands_info = []
        if results.multi_hand_landmarks:
            for i, landmarks in enumerate(results.multi_hand_landmarks):
                hand_info = {
                    'landmarks': landmarks,
                    'handedness': results.multi_handedness[i] if results.multi_handedness else None,
                    'index': i
                }
                hands_info.append(hand_info)
        
        return hands_info
    
    def draw_landmarks(self, image: np.ndarray, landmarks, hand_index: int):
        """Vẽ landmarks lên ảnh"""
        colors = [(0, 255, 0), (255, 0, 0)]  # Green for Player 1, Blue for Player 2
        color = colors[hand_index % 2]
        
        self.mp_drawing.draw_landmarks(
            image, landmarks, self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=2),
            self.mp_drawing.DrawingSpec(color=color, thickness=2)
        )

class AlgorithmicGameModel:
    """Class sử dụng thuật toán thuần để detect gesture"""
    
    def __init__(self, use_enhanced: bool = True):
        if use_enhanced:
            self.detector = EnhancedAlgorithmicDetector()
            print("Using Enhanced Algorithmic Gesture Detector")
        else:
            self.detector = AlgorithmicGestureDetector()
            print("Using Basic Algorithmic Gesture Detector")
    
    def predict(self, landmarks, confidence_threshold: float = 0.8) -> Tuple[Optional[str], float]:
        """Predict gesture từ landmarks"""
        if not landmarks:
            return None, 0.0
        
        gesture_type, confidence = self.detector.detect_gesture(landmarks)
        
        if gesture_type != GestureType.UNKNOWN and confidence >= confidence_threshold:
            return gesture_type.value, confidence
        else:
            return None, confidence
    
    def get_detailed_info(self, landmarks) -> dict:
        """Lấy thông tin chi tiết về gesture detection"""
        return self.detector.get_gesture_details(landmarks)

class GameLogic:
    """Class xử lý logic game"""
    
    @staticmethod
    def determine_winner(player1_choice: str, player2_choice: str) -> str:
        """Xác định người thắng"""
        if player1_choice == player2_choice:
            return "Tie"
        
        if not player1_choice and not player2_choice:
            return "No gestures detected"
        elif not player1_choice:
            return "Player 2"
        elif not player2_choice:
            return "Player 1"
        
        winning_combinations = {
            "Rock": "Scissors",
            "Paper": "Rock",
            "Scissors": "Paper"
        }
        
        if winning_combinations.get(player1_choice) == player2_choice:
            return "Player 1"
        else:
            return "Player 2"

class GameRenderer:
    """Class để render UI"""
    
    @staticmethod
    def draw_countdown(image: np.ndarray, countdown: int):
        """Vẽ đếm ngược"""
        h, w = image.shape[:2]
        text = str(countdown) if countdown > 0 else "SHOW YOUR HANDS!"
        font_scale = 2 if countdown > 0 else 1.5
        thickness = 4
        
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        x = (w - text_w) // 2
        y = (h + text_h) // 2
        
        color = (0, 255, 255) if countdown > 0 else (0, 255, 0)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
                   font_scale, color, thickness)
    
    @staticmethod
    def draw_predictions(image: np.ndarray, predictions: List[Tuple[Optional[str], float]], details: List[dict] = None):
        """Vẽ kết quả prediction với thông tin chi tiết"""
        h, w = image.shape[:2]
        
        for i, (prediction, confidence) in enumerate(predictions):
            player_name = f"Player {i + 1}"
            
            if prediction:
                text = f"{player_name}: {prediction} ({confidence:.2f})"
                color = (0, 255, 0) if i == 0 else (255, 0, 0)
            else:
                text = f"{player_name}: No gesture"
                color = (0, 0, 255)
                
            y_pos = 30 + i * 80
            cv2.putText(image, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, color, 2)
            
            # Hiển thị chi tiết finger states nếu có
            if details and i < len(details) and details[i]:
                detail = details[i]
                if 'finger_states' in detail:
                    finger_info = detail['finger_states']
                    fingers_text = f"  T:{int(finger_info.get('thumb', 0))} I:{int(finger_info.get('index', 0))} M:{int(finger_info.get('middle', 0))} R:{int(finger_info.get('ring', 0))} P:{int(finger_info.get('pinky', 0))}"
                    cv2.putText(image, fingers_text, (10, y_pos + 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    extended_count = detail.get('extended_count', 0)
                    count_text = f"  Extended fingers: {extended_count}"
                    cv2.putText(image, count_text, (10, y_pos + 45), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    @staticmethod
    def draw_game_result(image: np.ndarray, player1_choice: str, player2_choice: str, winner: str):
        """Vẽ kết quả game"""
        h, w = image.shape[:2]
        
        cv2.putText(image, f"Player 1: {player1_choice or 'No gesture'}", (10, h - 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(image, f"Player 2: {player2_choice or 'No gesture'}", (10, h - 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        winner_text = f"Winner: {winner}"
        if winner == "Player 1":
            color = (0, 255, 0)
        elif winner == "Player 2":
            color = (255, 0, 0)
        else:
            color = (255, 255, 255)
            
        cv2.putText(image, winner_text, (10, h - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        cv2.putText(image, "Press SPACE for new round", (10, h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

class AlgorithmicRockPaperScissorsGame:
    """Main game class sử dụng thuật toán thuần"""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.hand_detector = HandDetector()
        self.model = AlgorithmicGameModel(config.use_enhanced_detector)
        self.game_logic = GameLogic()
        self.renderer = GameRenderer()
        
        # Game state
        self.game_state = "waiting"
        self.countdown_start = None
        self.result_start = None
        self.current_predictions = [None, None]
        self.current_confidences = [0.0, 0.0]
        self.current_details = [None, None]
        self.player_choices = [None, None]
        self.winner = None
    
    def run(self):
        """Chạy game chính"""
        cap = cv2.VideoCapture(self.config.camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Rock Paper Scissors Game - Algorithmic Detection!")
        print("Press 'SPACE' to start a round, 'q' to quit")
        print("Press 'd' to toggle debug info")
        print("Player 1: Green, Player 2: Blue")
        
        show_debug = False
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                
                self.process_frame(frame)
                self.render_ui(frame, show_debug)
                
                cv2.imshow('Algorithmic Rock Paper Scissors Game', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    if self.game_state == "waiting":
                        self.start_countdown()
                    elif self.game_state == "result":
                        self.reset_game()
                elif key == ord('d'):
                    show_debug = not show_debug
                    print(f"Debug mode: {'ON' if show_debug else 'OFF'}")
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def process_frame(self, frame: np.ndarray):
        """Xử lý frame"""
        current_time = time.time()
        
        hands_info = self.hand_detector.detect_hands(frame)
        
        self.current_predictions = [None, None]
        self.current_confidences = [0.0, 0.0]
        self.current_details = [None, None]
        
        for i, hand_info in enumerate(hands_info[:2]):
            landmarks = hand_info['landmarks']
            
            self.hand_detector.draw_landmarks(frame, landmarks, i)
            
            prediction, confidence = self.model.predict(landmarks, self.config.confidence_threshold)
            detail_info = self.model.get_detailed_info(landmarks)
            
            self.current_predictions[i] = prediction
            self.current_confidences[i] = confidence
            self.current_details[i] = detail_info
        
        if self.game_state == "countdown":
            if self.countdown_start is None:
                self.countdown_start = current_time
            
            elapsed = current_time - self.countdown_start
            countdown = self.config.countdown_time - int(elapsed)
            
            if countdown <= 0:
                self.capture_player_choices()
                self.game_state = "result"
                self.result_start = current_time
        
        elif self.game_state == "result":
            if current_time - self.result_start > self.config.result_display_time:
                pass
    
    def render_ui(self, frame: np.ndarray, show_debug: bool = False):
        """Render UI elements"""
        if self.game_state == "waiting":
            cv2.putText(frame, "Press SPACE to start round", (10, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            # cv2.putText(frame, "Algorithmic Detection - No ML needed!", (10, 130), 
            #            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            predictions_with_confidence = list(zip(self.current_predictions, self.current_confidences))
            details = self.current_details if show_debug else None
            self.renderer.draw_predictions(frame, predictions_with_confidence, details)
            
        elif self.game_state == "countdown":
            elapsed = time.time() - self.countdown_start
            countdown = self.config.countdown_time - int(elapsed)
            self.renderer.draw_countdown(frame, countdown)
            
        elif self.game_state == "result":
            self.renderer.draw_game_result(frame, self.player_choices[0], 
                                         self.player_choices[1], self.winner)
    
    def start_countdown(self):
        """Bắt đầu đếm ngược"""
        self.game_state = "countdown"
        self.countdown_start = None
    
    def capture_player_choices(self):
        """Capture lựa chọn của players"""
        self.player_choices[0] = self.current_predictions[0]
        self.player_choices[1] = self.current_predictions[1]
        
        self.winner = self.game_logic.determine_winner(
            self.player_choices[0], 
            self.player_choices[1]
        )
        
        # Print detailed results
        print(f"\n--- Round Result ---")
        print(f"Player 1: {self.player_choices[0]} (conf: {self.current_confidences[0]:.2f})")
        print(f"Player 2: {self.player_choices[1]} (conf: {self.current_confidences[1]:.2f})")
        print(f"Winner: {self.winner}")
    
    def reset_game(self):
        """Reset game state"""
        self.game_state = "waiting"
        self.player_choices = [None, None]
        self.winner = None
        self.countdown_start = None
        self.result_start = None

def main():
    """Hàm main"""
    config = GameConfig()
    game = AlgorithmicRockPaperScissorsGame(config)
    game.run()

if __name__ == "__main__":
    main()