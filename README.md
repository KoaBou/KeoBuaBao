# Rock Paper Scissors Game

A real-time Rock Paper Scissors game using computer vision and machine learning.

## Features

- Real-time hand detection using MediaPipe
- TensorFlow Lite model for gesture recognition
- Two-player gameplay with scoring system
- Visual feedback and countdown timer
- Confidence-based scoring multipliers

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Run the game:
```bash
python3 main.py
```

## Usage

- Press **SPACE** to start a round
- Show your rock, paper, or scissors gesture when the countdown reaches zero
- Press **Q** to quit the game

## Code Structure

The code has been refactored into several classes for better organization:

- `GameConfig`: Configuration management
- `GameState`: Game state tracking
- `ModelManager`: TensorFlow Lite model handling
- `CameraManager`: Camera operations
- `GameRenderer`: UI rendering
- `RockPaperScissorsGame`: Main game orchestration

## Files

- `main.py`: Main game application with refactored class structure
- `utils.py`: Utility functions for image processing and game logic
- `requirements.txt`: Python dependencies
- `*.tflite`: TensorFlow Lite models for gesture recognition

## Improvements Made

1. **Code Organization**: Separated concerns into different classes
2. **Error Handling**: Added proper exception handling and logging
3. **Type Hints**: Added comprehensive type annotations
4. **Configuration**: Made game parameters configurable
5. **Resource Management**: Proper cleanup of camera and OpenCV resources
6. **Documentation**: Added docstrings and comments
7. **Constants**: Moved magic numbers to configuration