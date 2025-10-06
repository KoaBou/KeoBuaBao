import cv2
import tensorflow as tf
import logging
from typing import Tuple, Optional, List
from dataclasses import dataclass
from mediapipe.python.solutions import hands as mp_hands

from utils import get_prediction, decide_winner, countdown_overlay, draw_with_hands, draw_overlay, draw_result


@dataclass
class GameConfig:
    """Configuration class for game parameters."""
    model_path: str = "models/simple_cnn_model_20251001_150247.tflite"
    camera_index: int = 0
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    result_display_time: int = 2000
    error_display_time: int = 1500
    window_name: str = "Rock Paper Scissors"


@dataclass
class GameState:
    """Holds the current game state."""
    score1: float = 0.0
    score2: float = 0.0
    is_running: bool = True


class ModelManager:
    """Manages the TensorFlow Lite model."""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.interpreter: Optional[tf.lite.Interpreter] = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load and initialize the TensorFlow Lite model."""
        try:
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            logging.info(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            logging.error(f"Failed to load model from {self.model_path}: {e}")
            raise
    
    def predict(self, hand_data, player_name: str) -> Tuple[str, float]:
        """Make a prediction using the loaded model."""
        if self.interpreter is None:
            raise RuntimeError("Model not loaded")
        
        return get_prediction(
            self.interpreter, 
            hand_data, 
            logging=logging.getLogger("RPS"), 
            mgs=player_name
        )


class CameraManager:
    """Manages camera operations."""
    
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.cap: Optional[cv2.VideoCapture] = None
        self._initialize_camera()
    
    def _initialize_camera(self) -> None:
        """Initialize the camera."""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera at index {self.camera_index}")
            logging.info(f"Camera initialized successfully at index {self.camera_index}")
        except Exception as e:
            logging.error(f"Failed to initialize camera: {e}")
            raise
    
    def read_frame(self) -> Tuple[bool, Optional[cv2.Mat]]:
        """Read a frame from the camera."""
        if self.cap is None:
            return False, None
        
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)  # Mirror the frame
        return ret, frame
    
    def release(self) -> None:
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            logging.info("Camera resources released")


class GameRenderer:
    """Handles all game rendering operations."""
    
    def __init__(self, window_name: str):
        self.window_name = window_name
    
    def draw_main_screen(self, frame: cv2.Mat, state: GameState, rois: List) -> cv2.Mat:
        """Draw the main game screen."""
        frame, rois = draw_with_hands(frame, self._get_hands_detector())
        frame = draw_overlay(frame, state.score1, state.score2)
        
        # Add instruction text
        cv2.putText(
            frame, "Press SPACE to start round", (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2
        )
        return frame
    
    def draw_result_screen(self, frame: cv2.Mat, state: GameState, 
                          move1: str, conf1: float, move2: str, conf2: float, 
                          result: str, color: Tuple[int, int, int]) -> cv2.Mat:
        """Draw the result screen after a round."""
        frame = draw_overlay(frame, state.score1, state.score2)
        h, w, _ = frame.shape
        
        # Draw player moves and confidence
        cv2.putText(
            frame, f"P1: {move1} ({conf1:.2f})", (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
        )
        cv2.putText(
            frame, f"P2: {move2} ({conf2:.2f})", (w-300, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2
        )
        
        return draw_result(frame, result, color)
    
    def draw_error_screen(self, frame: cv2.Mat, state: GameState, error_msg: str) -> cv2.Mat:
        """Draw error screen when not enough hands are detected."""
        frame = draw_overlay(frame, state.score1, state.score2)
        return draw_result(frame, error_msg, (0, 0, 255))
    
    def show_frame(self, frame: cv2.Mat) -> None:
        """Display the frame."""
        cv2.imshow(self.window_name, frame)
    
    def _get_hands_detector(self):
        """Get the hands detector instance."""
        # This should be passed in or managed differently in a real refactor
        # For now, keeping compatibility with existing code
        return mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )


class RockPaperScissorsGame:
    """Main game class that orchestrates the entire game."""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.state = GameState()
        
        # Initialize components
        self.model_manager = ModelManager(config.model_path)
        self.camera_manager = CameraManager(config.camera_index)
        self.renderer = GameRenderer(config.window_name)
        
        # Initialize hands detector
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_num_hands,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence
        )
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler()]
        )
        self.logger = logging.getLogger("RPS")
    
    def _calculate_score_multiplier(self, conf1: float, conf2: float, winner: str) -> float:
        """Calculate score multiplier based on confidence levels."""
        if "Player 1" in winner:
            return 1 + conf1 - conf2
        elif "Player 2" in winner:
            return 1 + conf2 - conf1
        return 0
    
    def _get_result_color(self, result: str) -> Tuple[int, int, int]:
        """Get color for result display."""
        if "Player 1" in result:
            return (0, 0, 255)  # Red
        elif "Player 2" in result:
            return (255, 0, 0)  # Blue
        else:
            return (0, 255, 0)  # Green for tie
    
    def _process_round(self) -> None:
        """Process a single game round."""
        if not countdown_overlay(self.camera_manager.cap, self.hands):
            return
        
        ret, snapshot = self.camera_manager.read_frame()
        if not ret:
            return
        
        snapshot, rois = draw_with_hands(snapshot, self.hands)
        
        if len(rois) >= 2:
            self._handle_valid_round(snapshot, rois)
        else:
            self._handle_invalid_round(snapshot)
    
    def _handle_valid_round(self, snapshot: cv2.Mat, rois: List) -> None:
        """Handle a round with valid hand detection."""
        (hand2, _), (hand1, _) = rois[:2]
        
        # Get predictions
        move1, conf1 = self.model_manager.predict(hand1, "player1")
        move2, conf2 = self.model_manager.predict(hand2, "player2")
        result = decide_winner(move1, move2)
        
        # Update scores
        multiplier = self._calculate_score_multiplier(conf1, conf2, result)
        if "Player 1" in result:
            self.state.score1 += multiplier
        elif "Player 2" in result:
            self.state.score2 += multiplier
        
        # Display result
        color = self._get_result_color(result)
        result_frame = self.renderer.draw_result_screen(
            snapshot, self.state, move1, conf1, move2, conf2, result, color
        )
        
        self.renderer.show_frame(result_frame)
        cv2.waitKey(self.config.result_display_time)
    
    def _handle_invalid_round(self, snapshot: cv2.Mat) -> None:
        """Handle a round with insufficient hand detection."""
        error_frame = self.renderer.draw_error_screen(
            snapshot, self.state, "Need 2 hands!"
        )
        self.renderer.show_frame(error_frame)
        cv2.waitKey(self.config.error_display_time)
    
    def run(self) -> None:
        """Main game loop."""
        try:
            self.logger.info("Starting Rock Paper Scissors game")
            
            while self.state.is_running:
                ret, frame = self.camera_manager.read_frame()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    break
                
                # Draw main screen
                main_frame = self.renderer.draw_main_screen(frame, self.state, [])
                self.renderer.show_frame(main_frame)
                
                # Handle user input
                key = cv2.waitKey(1) & 0xFF
                
                if key == 32:  # SPACE
                    self._process_round()
                elif key == ord('q'):
                    self.state.is_running = False
                    
        except Exception as e:
            self.logger.error(f"Game error: {e}")
        finally:
            self._cleanup()
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        self.camera_manager.release()
        cv2.destroyAllWindows()
        self.logger.info("Game ended, resources cleaned up")


def main() -> None:
    """Main entry point."""
    config = GameConfig()
    game = RockPaperScissorsGame(config)
    game.run()


if __name__ == "__main__":
    main()
