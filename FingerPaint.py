#type:ignore

import cv2
import numpy as np
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

class FingerPainter:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only track one hand for painting
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = solutions.drawing_utils
        self.mp_drawing_styles = solutions.drawing_styles
        
        # Drawing state
        self.canvas = None
        self.prev_point = None
        self.drawing = True
        self.drawing_color = (0, 255, 0)  # Start with green (BGR)
        self.brush_size = 5
        self.colors = {
            '1': (0, 255, 0),   # Green
            '2': (255, 0, 0),   # Blue
            '3': (0, 0, 255),   # Red
            '4': (255, 255, 0), # Cyan
            '5': (255, 0, 255), # Magenta
            '6': (0, 255, 255), # Yellow
            '7': (255, 255, 255), # White
            '8': (0, 0, 0)      # Black
        }
        
        # Finger tip indices (MediaPipe landmarks)
        self.FINGER_TIPS = [
            self.mp_hands.HandLandmark.INDEX_FINGER_TIP,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            self.mp_hands.HandLandmark.RING_FINGER_TIP,
            self.mp_hands.HandLandmark.PINKY_TIP,
            self.mp_hands.HandLandmark.THUMB_TIP
        ]
        
        # For gesture detection
        self.gesture_history = []
        self.gesture_buffer_size = 5
    
    def get_fingertip_position(self, hand_landmarks, frame_shape, finger_index=0):
        """Get position of a specific fingertip (default: index finger)"""
        if finger_index >= len(self.FINGER_TIPS):
            finger_index = 0
        
        landmark = hand_landmarks.landmark[self.FINGER_TIPS[finger_index]]
        
        # Convert normalized coordinates to pixel coordinates
        height, width = frame_shape[:2]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        
        return (x, y)
    
    def detect_gesture(self, hand_landmarks):
        """Detect if index finger is pointing (others closed)"""
        # Get y-coordinates of all finger tips and MCP joints
        tips_y = []
        mcp_y = []
        
        # Check each finger (excluding thumb for simplicity)
        for tip in [self.mp_hands.HandLandmark.INDEX_FINGER_TIP,
                    self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                    self.mp_hands.HandLandmark.RING_FINGER_TIP,
                    self.mp_hands.HandLandmark.PINKY_TIP]:
            tips_y.append(hand_landmarks.landmark[tip].y)
            mcp_y.append(hand_landmarks.landmark[tip - 2].y)  # MCP is tip - 2
        
        # Check if index finger is up and others are down
        index_up = tips_y[0] < mcp_y[0]  # Index finger tip above MCP
        others_down = all(tips_y[i] > mcp_y[i] for i in range(1, 4))
        
        return index_up and others_down
    
    def draw_on_canvas(self, current_point):
        """Draw line from previous point to current point"""
        if not self.drawing or current_point is None:
            return
        
        if self.prev_point is not None:
            # Calculate distance between points
            dist = np.sqrt((current_point[0] - self.prev_point[0])**2 + 
                          (current_point[1] - self.prev_point[1])**2)
            
            # Skip if distance is too large (avoid connecting distant points)
            if dist < 100:
                cv2.line(self.canvas, self.prev_point, current_point, 
                        self.drawing_color, self.brush_size)
        
        self.prev_point = current_point
    
    def clear_canvas(self):
        """Clear the drawing canvas"""
        if self.canvas is not None:
            self.canvas = np.zeros_like(self.canvas)
        self.prev_point = None
    
    def blend_frames(self, frame, canvas, alpha=0.7):
        """Blend webcam frame with canvas"""
        return cv2.addWeighted(frame, alpha, canvas, 1 - alpha, 0)
    
    def draw_ui(self, frame, fingertip=None, is_pointing=False):
        """Draw user interface elements"""
        # Mode indicator
        mode_text = "DRAWING" if self.drawing else "MOVING"
        mode_color = (0, 255, 0) if self.drawing else (0, 165, 255)
        
        # Current color indicator
        color_circle_pos = (frame.shape[1] - 70, 50)
        cv2.circle(frame, color_circle_pos, 25, self.drawing_color, -1)
        cv2.circle(frame, color_circle_pos, 27, (255, 255, 255), 2)
        cv2.putText(frame, "Color", (frame.shape[1] - 85, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        instructions = [
            "Controls:",
            "Q - Quit",
            "C - Clear canvas",
            "D - Toggle draw/move",
            "1-8 - Change color",
            "+/- - Brush size",
            "P - Print gesture"
        ]
        
        y_offset = 30
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (10, y_offset + i*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Status information
        cv2.putText(frame, f"Mode: {mode_text}", (10, frame.shape[0] - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)
        cv2.putText(frame, f"Brush: {self.brush_size}px", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Gesture indicator
        if is_pointing:
            cv2.putText(frame, "POINTING", (frame.shape[1] - 150, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Draw fingertip marker
        if fingertip:
            marker_color = self.drawing_color if self.drawing else (255, 255, 255)
            cv2.circle(frame, fingertip, 15, marker_color, 2)
            cv2.circle(frame, fingertip, 8, marker_color, -1)
    
    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        
        print("=== Finger Paint with MediaPipe ===")
        print("Point with index finger to draw!")
        print("Controls:")
        print("  Q - Quit")
        print("  C - Clear canvas")
        print("  D - Toggle draw/move mode")
        print("  1-8 - Change colors")
        print("  +/- - Adjust brush size")
        print("  P - Print hand landmarks (debug)")
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to capture frame")
                break
            
            # Flip and prepare frame
            frame = cv2.resize(frame, (1650,1050))
            frame = cv2.flip(frame, 1)
            if self.canvas is None:
                self.canvas = np.zeros_like(frame)
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            
            # Process with MediaPipe
            results = self.hands.process(rgb_frame)
            
            # Convert back to BGR for OpenCV
            rgb_frame.flags.writeable = True
            frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            
            fingertip = None
            is_pointing = False
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks (optional, can be disabled)
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Get index fingertip position
                    fingertip = self.get_fingertip_position(hand_landmarks, frame.shape, 0)
                    
                    # Detect if pointing (index finger extended, others closed)
                    is_pointing = self.detect_gesture(hand_landmarks)
                    
                    # Draw only when pointing (for more precise control)
                    if is_pointing:
                        self.draw_on_canvas(fingertip)
                    else:
                        self.prev_point = None  # Reset when not pointing
            else:
                # No hand detected, reset drawing point
                self.prev_point = None
            
            # Blend canvas with frame
            output = self.blend_frames(frame, self.canvas)
            
            # Draw UI elements
            self.draw_ui(output, fingertip, is_pointing)
            
            # Show the output
            cv2.imshow('Finger Paint with MediaPipe', output)
            
            # Handle keyboard input
            key = cv2.waitKey(5) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.clear_canvas()
            elif key == ord('d'):
                self.drawing = not self.drawing
                self.prev_point = None
                print(f"Drawing mode: {'ON' if self.drawing else 'OFF'}")
            elif key in [ord(str(i)) for i in range(1, 9)]:
                color_key = chr(key)
                self.drawing_color = self.colors.get(color_key, (0, 255, 0))
                print(f"Color changed to {color_key}")
            elif key == ord('+') or key == ord('='):
                self.brush_size = min(self.brush_size + 1, 20)
                print(f"Brush size: {self.brush_size}")
            elif key == ord('-'):
                self.brush_size = max(self.brush_size - 1, 1)
                print(f"Brush size: {self.brush_size}")
            elif key == ord('p'):
                if results.multi_hand_landmarks:
                    print("Hand detected - landmarks available")
                else:
                    print("No hand detected")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()

def main():
    painter = FingerPainter()
    painter.run()

if __name__ == "__main__":
    print(cv2.__version__)
    main()