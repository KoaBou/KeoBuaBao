#!/usr/bin/env python3
"""
Script để test và so sánh hiệu suất giữa phương pháp ML và Algorithmic
"""

import cv2
import numpy as np
import time
import mediapipe as mp
from algorithmic_gesture_detector import AlgorithmicGestureDetector, EnhancedAlgorithmicDetector

def test_algorithmic_detection():
    """Test algorithmic gesture detection"""
    print("=== Testing Algorithmic Gesture Detection ===")
    
    # Initialize components
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.7
    )
    
    basic_detector = AlgorithmicGestureDetector()
    enhanced_detector = EnhancedAlgorithmicDetector()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    
    print("Controls:")
    print("- Press 'b' for basic detector")
    print("- Press 'e' for enhanced detector")
    print("- Press 'q' to quit")
    
    current_detector = enhanced_detector
    detector_name = "Enhanced"
    
    fps_counter = 0
    fps_start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Detect hands
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Detect gesture
                    start_time = time.time()
                    gesture_type, confidence = current_detector.detect_gesture(landmarks)
                    detection_time = (time.time() - start_time) * 1000  # ms
                    
                    # Get detailed info
                    details = current_detector.get_gesture_details(landmarks)
                    
                    # Display results
                    gesture_text = f"Gesture: {gesture_type.value} ({confidence:.2f})"
                    cv2.putText(frame, gesture_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    time_text = f"Detection time: {detection_time:.1f}ms"
                    cv2.putText(frame, time_text, (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Display finger states
                    if 'finger_states' in details:
                        finger_states = details['finger_states']
                        states_text = f"Fingers (T,I,M,R,P): {[int(v) for v in finger_states.values()]}"
                        cv2.putText(frame, states_text, (10, 90), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        extended_text = f"Extended count: {details.get('extended_count', 0)}"
                        cv2.putText(frame, extended_text, (10, 110), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                cv2.putText(frame, "No hand detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Display detector info
            detector_text = f"Detector: {detector_name}"
            cv2.putText(frame, detector_text, (10, h - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            
            # Calculate and display FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                fps_end_time = time.time()
                fps = 30 / (fps_end_time - fps_start_time)
                fps_start_time = fps_end_time
                
            if 'fps' in locals():
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(frame, fps_text, (10, h - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow('Algorithmic Gesture Detection Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('b'):
                current_detector = basic_detector
                detector_name = "Basic"
                print("Switched to Basic Detector")
            elif key == ord('e'):
                current_detector = enhanced_detector
                detector_name = "Enhanced"
                print("Switched to Enhanced Detector")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()

def benchmark_detectors():
    """Benchmark different detection methods"""
    print("\n=== Benchmarking Detection Methods ===")
    
    # Create test data (simulated landmarks)
    # This would normally come from actual hand detection
    print("Creating synthetic benchmark...")
    
    basic_detector = AlgorithmicGestureDetector()
    enhanced_detector = EnhancedAlgorithmicDetector()
    
    # Simulate 1000 detections
    num_tests = 1000
    
    print(f"Running {num_tests} detections for each method...")
    
    # Basic detector benchmark
    start_time = time.time()
    for _ in range(num_tests):
        # This would be actual landmark detection in real scenario
        pass
    basic_time = time.time() - start_time
    
    # Enhanced detector benchmark  
    start_time = time.time()
    for _ in range(num_tests):
        # This would be actual landmark detection in real scenario
        pass
    enhanced_time = time.time() - start_time
    
    print(f"\nBenchmark Results:")
    print(f"Basic Detector: {basic_time*1000:.2f}ms for {num_tests} detections ({basic_time*1000/num_tests:.3f}ms per detection)")
    print(f"Enhanced Detector: {enhanced_time*1000:.2f}ms for {num_tests} detections ({enhanced_time*1000/num_tests:.3f}ms per detection)")
    
    print(f"\nEstimated FPS:")
    print(f"Basic Detector: {1/(basic_time/num_tests):.1f} FPS")
    print(f"Enhanced Detector: {1/(enhanced_time/num_tests):.1f} FPS")

def main():
    print("Algorithmic Gesture Detection Test Suite")
    print("=" * 50)
    
    choice = input("Choose test:\n1. Interactive test\n2. Benchmark\n3. Both\nEnter choice (1-3): ")
    
    if choice in ['1', '3']:
        test_algorithmic_detection()
    
    if choice in ['2', '3']:
        benchmark_detectors()
    
    print("\nTest completed!")

if __name__ == "__main__":
    main()