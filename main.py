import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import random
import time
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
from enum import Enum

class GameChoice(Enum):
    ROCK = "Rock"
    PAPER = "Paper"
    SCISSORS = "Scissors"

@dataclass
class GameConfig:
    """Cấu hình game"""
    model_path: str = "models/simple_cnn_model_20251001_142124.tflite"
    camera_index: int = 0
    roi_size: Tuple[int, int] = (224, 224)  # Kích thước ROI cho model
    confidence_threshold: float = 0.7
    countdown_time: int = 3
    result_display_time: int = 3
    
class HandDetector:
    """Class để detect và extract ROI từ bàn tay"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Tăng lên 2 để detect 2 bàn tay
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
    
    def detect_hands(self, image: np.ndarray) -> List[Dict]:
        """
        Detect tất cả bàn tay và trả về danh sách thông tin landmarks
        """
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
    
    def extract_hand_roi(self, image: np.ndarray, landmarks, roi_size: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        Extract ROI từ bàn tay dựa trên landmarks
        """
        h, w = image.shape[:2]
        
        # Lấy tọa độ của tất cả landmarks
        x_coords = [landmark.x * w for landmark in landmarks.landmark]
        y_coords = [landmark.y * h for landmark in landmarks.landmark]
        
        # Tính bounding box
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Mở rộng bounding box một chút
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Extract ROI
        roi = image[y_min:y_max, x_min:x_max]
        
        if roi.size > 0:
            # Resize về kích thước mong muốn
            roi_resized = cv2.resize(roi, roi_size)
            return roi_resized
        
        return None
    
    def draw_landmarks(self, image: np.ndarray, landmarks, hand_index: int):
        """Vẽ landmarks lên ảnh với màu khác nhau cho mỗi tay"""
        colors = [(0, 255, 0), (255, 0, 0)]  # Green for Player 1, Blue for Player 2
        color = colors[hand_index % 2]
        
        # Vẽ landmarks với màu tùy chỉnh
        self.mp_drawing.draw_landmarks(
            image, landmarks, self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=2),
            self.mp_drawing.DrawingSpec(color=color, thickness=2)
        )

class GameModel:
    """Class để load và sử dụng model classification"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.class_names = ["Rock", "Paper", "Scissors"]
        self.load_model()
    
    def load_model(self):
        """Load TensorFlow Lite model"""
        try:
            # Load TFLite model
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            
            # Get input and output tensors
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            print(f"TFLite model loaded successfully from {self.model_path}")
            print(f"Input shape: {self.input_details[0]['shape']}")
            print(f"Output shape: {self.output_details[0]['shape']}")
            
        except Exception as e:
            print(f"Error loading TFLite model: {e}")
            # Tạo model demo nếu không load được
            self.create_demo_model()
    
    def create_demo_model(self):
        """Tạo model demo cho testing"""
        print("Creating demo Keras model for testing...")
        self.interpreter = None
        # Tạo model Keras thông thường làm fallback
        self.keras_model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(3, activation='softmax')
        ])
        self.keras_model.compile(optimizer='adam', loss='categorical_crossentropy')
    
    def predict(self, roi: np.ndarray, confidence_threshold: float = 0.7) -> Tuple[Optional[str], float]:
        """
        Predict gesture từ ROI
        """
        try:
            if self.interpreter is not None:
                # Sử dụng TFLite interpreter
                return self._predict_tflite(roi, confidence_threshold)
            elif hasattr(self, 'keras_model'):
                # Sử dụng Keras model làm fallback
                return self._predict_keras(roi, confidence_threshold)
            else:
                return None, 0.0
                
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None, 0.0
    
    def _predict_tflite(self, roi: np.ndarray, confidence_threshold: float) -> Tuple[Optional[str], float]:
        """Predict using TFLite interpreter"""
        # Preprocess image for TFLite
        processed_roi = self.preprocess_image_tflite(roi)
        
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], processed_roi)
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        predictions = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        
        if confidence >= confidence_threshold:
            return self.class_names[predicted_class], float(confidence)
        else:
            return None, float(confidence)
    
    def _predict_keras(self, roi: np.ndarray, confidence_threshold: float) -> Tuple[Optional[str], float]:
        """Predict using Keras model (fallback)"""
        # Preprocess image for Keras
        processed_roi = self.preprocess_image_keras(roi)
        
        # Predict
        predictions = self.keras_model.predict(processed_roi, verbose=0)
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        
        if confidence >= confidence_threshold:
            return self.class_names[predicted_class], float(confidence)
        else:
            return None, float(confidence)
    
    def preprocess_image_tflite(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image cho TFLite model"""
        # Resize to input size required by model
        input_shape = self.input_details[0]['shape']
        height, width = input_shape[1], input_shape[2]
        
        # Resize image
        resized = cv2.resize(image, (width, height))
        
        # Check if model expects float32 or uint8
        if self.input_details[0]['dtype'] == np.float32:
            # Normalize to [0, 1]
            processed = resized.astype(np.float32) / 255.0
        else:
            # Keep as uint8
            processed = resized.astype(np.uint8)
        
        # Add batch dimension
        processed = np.expand_dims(processed, axis=0)
        return processed
    
    def preprocess_image_keras(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image cho Keras model"""
        # Normalize pixel values
        processed = image.astype(np.float32) / 255.0
        # Add batch dimension
        processed = np.expand_dims(processed, axis=0)
        return processed
    
class GameLogic:
    """Class xử lý logic game"""
    
    @staticmethod
    def determine_winner(player1_choice: str, player2_choice: str) -> str:
        """Xác định người thắng giữa 2 người chơi"""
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
    """Class để render UI của game"""
    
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
    def draw_predictions(image: np.ndarray, predictions: List[Tuple[Optional[str], float]]):
        """Vẽ kết quả prediction cho cả 2 tay"""
        h, w = image.shape[:2]
        
        for i, (prediction, confidence) in enumerate(predictions):
            player_name = f"Player {i + 1}"
            
            if prediction:
                text = f"{player_name}: {prediction} ({confidence:.2f})"
                color = (0, 255, 0) if i == 0 else (255, 0, 0)  # Green for P1, Blue for P2
            else:
                text = f"{player_name}: No gesture"
                color = (0, 0, 255)  # Red
                
            y_pos = 30 + i * 30
            cv2.putText(image, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, color, 2)
    
    @staticmethod
    def draw_game_result(image: np.ndarray, player1_choice: str, player2_choice: str, winner: str):
        """Vẽ kết quả game"""
        h, w = image.shape[:2]
        
        # Player 1 choice
        cv2.putText(image, f"Player 1: {player1_choice or 'No gesture'}", (10, h - 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Player 2 choice  
        cv2.putText(image, f"Player 2: {player2_choice or 'No gesture'}", (10, h - 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # Winner
        winner_text = f"Winner: {winner}"
        if winner == "Player 1":
            color = (0, 255, 0)  # Green
        elif winner == "Player 2":
            color = (255, 0, 0)  # Blue
        else:
            color = (255, 255, 255)  # White for tie or no detection
            
        cv2.putText(image, winner_text, (10, h - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Instructions
        cv2.putText(image, "Press SPACE for new round", (10, h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    @staticmethod
    def draw_roi_boxes(image: np.ndarray, hands_info: List[Dict]):
        """Vẽ box ROI cho tất cả bàn tay"""
        h, w = image.shape[:2]
        colors = [(0, 255, 0), (255, 0, 0)]  # Green for P1, Blue for P2
        
        for i, hand_info in enumerate(hands_info):
            landmarks = hand_info['landmarks']
            color = colors[i % 2]
            
            x_coords = [landmark.x * w for landmark in landmarks.landmark]
            y_coords = [landmark.y * h for landmark in landmarks.landmark]
            
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            
            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Thêm label player
            cv2.putText(image, f"P{i+1}", (x_min, y_min-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

class RockPaperScissorsGame:
    """Main game class cho 2 người chơi"""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.hand_detector = HandDetector()
        self.model = GameModel(config.model_path)
        self.game_logic = GameLogic()
        self.renderer = GameRenderer()
        
        # Game state
        self.game_state = "waiting"  # waiting, countdown, playing, result
        self.countdown_start = None
        self.result_start = None
        self.current_predictions = [None, None]  # [Player1, Player2]
        self.current_confidences = [0.0, 0.0]
        self.player_choices = [None, None]  # [Player1, Player2]
        self.winner = None
    
    def run(self):
        """Chạy game chính"""
        cap = cv2.VideoCapture(self.config.camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Rock Paper Scissors Game - 2 Players!")
        print("Press 'SPACE' to start a round, 'q' to quit")
        print("Player 1: Green, Player 2: Blue")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)  # Mirror image
                
                # Process frame
                self.process_frame(frame)
                
                # Render UI
                self.render_ui(frame)
                
                cv2.imshow('Rock Paper Scissors Game - 2 Players', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    if self.game_state == "waiting":
                        self.start_countdown()
                    elif self.game_state == "result":
                        self.reset_game()
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def process_frame(self, frame: np.ndarray):
        """Xử lý frame chính"""
        current_time = time.time()
        
        # Detect hands
        hands_info = self.hand_detector.detect_hands(frame)
        
        # Reset predictions
        self.current_predictions = [None, None]
        self.current_confidences = [0.0, 0.0]
        
        # Process detected hands
        for i, hand_info in enumerate(hands_info[:2]):  # Chỉ lấy tối đa 2 tay
            landmarks = hand_info['landmarks']
            
            # Draw landmarks and ROI box
            self.hand_detector.draw_landmarks(frame, landmarks, i)
            
            # Extract ROI và predict
            roi = self.hand_detector.extract_hand_roi(frame, landmarks, self.config.roi_size)
            if roi is not None:
                prediction, confidence = self.model.predict(roi, self.config.confidence_threshold)
                self.current_predictions[i] = prediction
                self.current_confidences[i] = confidence
        
        # Draw ROI boxes
        if hands_info:
            self.renderer.draw_roi_boxes(frame, hands_info)
        
        # Game state management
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
                # Không tự động reset, chờ người dùng nhấn space
                pass
    
    def render_ui(self, frame: np.ndarray):
        """Render UI elements"""
        if self.game_state == "waiting":
            cv2.putText(frame, "Press SPACE to start round", (10, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, "Show your hands to the camera", (10, 130), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Show current predictions
            predictions_with_confidence = list(zip(self.current_predictions, self.current_confidences))
            self.renderer.draw_predictions(frame, predictions_with_confidence)
            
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
        """Capture lựa chọn của cả 2 player và tính kết quả"""
        self.player_choices[0] = self.current_predictions[0]
        self.player_choices[1] = self.current_predictions[1]
        
        self.winner = self.game_logic.determine_winner(
            self.player_choices[0], 
            self.player_choices[1]
        )
    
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
    game = RockPaperScissorsGame(config)
    game.run()

if __name__ == "__main__":
    main()