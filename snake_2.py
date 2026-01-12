"""
High-Performance Gesture-Controlled Snake Game
WITH VIDEO FEED DEBUG WINDOW - Shows hand tracking in real-time

Requirements:
    pip install arcade opencv-python mediapipe numpy

Run:
    python gesture_snake.py
"""

import arcade
import cv2
import mediapipe as mp
import numpy as np
import threading
import queue
import time
from collections import deque

# --------------------
# Game Constants
# --------------------
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800
SCREEN_TITLE = "Gesture Snake - Swipe to Control!"
GRID_SIZE = 40
CELL_SIZE = 20

# Colors
COLOR_BACKGROUND = (15, 23, 42)
COLOR_SNAKE_HEAD = (16, 185, 129)
COLOR_SNAKE_BODY = (52, 211, 153)
COLOR_FOOD = (239, 68, 68)
COLOR_GRID = (30, 41, 59)

# Performance Settings
VISION_FPS = 30
GAME_FPS = 60
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
GESTURE_QUEUE_MAX = 10


# --------------------
# Gesture Detector (Threaded) WITH VIDEO FEED
# --------------------
class GestureDetector:
    """
    Runs MediaPipe hand tracking in separate thread.
    Shows video feed with hand landmarks and swipe detection.
    """

    def __init__(self, out_queue, camera_index=0):
        
        self.last_wrist = None
        self.hand_dir_debounce = 0.20
        self.last_hand_dir_time = 0
        self.out_queue = out_queue
        self.camera_index = camera_index
        self.running = False
        self.thread = None

        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )

        # Swipe detection buffer - INCREASED SIZE
        self.pos_buffer = deque(maxlen=15)
        self.last_swipe_time = 0.0
        self.swipe_debounce = 0.4  # Increased debounce

        # Visual feedback
        self.current_gesture = "None"
        self.gesture_display_time = 0
        
        # Fist detection
        self.boost_active = False
        self.last_boost_time = 0.0
        self.boost_debounce = 0.3

        self.cap = None
        self.show_video = True

    def start(self):
        """Start gesture detection thread"""
        self.running = True

        # Try to open camera
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Warning: Camera {self.camera_index} not available, trying camera 1")
            self.cap = cv2.VideoCapture(1)

        if not self.cap.isOpened():
            print("ERROR: No camera available!")
            return

        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, VISION_FPS)

        # Start thread
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        print("✓ Gesture detection started with VIDEO FEED")
        print("✓ Video window will show hand tracking")

    def stop(self):
        """Stop gesture detection thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        print("✓ Gesture detection stopped")

    def _detect_swipe(self, landmark, frame_time):
        """Detect swipe from index finger movement - IMPROVED"""
        cur_time = frame_time
        self.pos_buffer.append({
            'x': landmark.x,
            'y': landmark.y,
            't': cur_time
        })

        if len(self.pos_buffer) < 8:
            return None

        if cur_time - self.last_swipe_time < self.swipe_debounce:
            return None

        # Calculate velocity over longer window
        start = self.pos_buffer[0]
        end = self.pos_buffer[-1]
        dx = end['x'] - start['x']
        dy = end['y'] - start['y']
        dt = end['t'] - start['t']

        if dt <= 0:
            return None

        # Calculate distance and speed
        distance = np.sqrt(dx * dx + dy * dy)
        speed = distance / dt

        # LOWERED threshold for easier detection
        if speed < 0.8:  # Was 1.2
            return None

        # Minimum distance threshold
        if distance < 0.15:  # Must move at least 15% of screen
            return None

        # Determine direction
        if abs(dx) > abs(dy):
            gesture = 'right' if dx > 0 else 'left'
        else:
            gesture = 'down' if dy > 0 else 'up'

        self.last_swipe_time = cur_time
        self.pos_buffer.clear()
        return gesture

    def _detect_fist(self, landmarks):
        """Detect closed fist by measuring finger spread"""
        wrist = landmarks.landmark[0]
        fingertip_indices = [8, 12, 16, 20]

        distances = []
        for idx in fingertip_indices:
            tip = landmarks.landmark[idx]
            dist = np.hypot(tip.x - wrist.x, tip.y - wrist.y)
            distances.append(dist)

        avg_dist = np.mean(distances)
        return avg_dist < 0.15  # Slightly relaxed

    def _draw_swipe_trail(self, frame):
        """Draw trail of finger movement"""
        if len(self.pos_buffer) < 2:
            return

        h, w = frame.shape[:2]
        points = []
        
        for i, pos in enumerate(self.pos_buffer):
            x = int(pos['x'] * w)
            y = int(pos['y'] * h)
            points.append((x, y))

        # Draw trail
        for i in range(1, len(points)):
            thickness = int(3 + i * 0.5)
            alpha = int(100 + i * 10)
            cv2.line(frame, points[i-1], points[i], (0, 255, 255), thickness)

    def _detection_loop(self):
        """Main detection loop WITH VIDEO DISPLAY"""
        cv2.namedWindow('Hand Tracking - Gesture Snake', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Hand Tracking - Gesture Snake', 640, 480)
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_time = time.time()
            
            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame
            results = self.hands.process(rgb_frame)

            # Draw on frame
            display_frame = frame.copy()
            hand_detected = False

            if results.multi_hand_landmarks:
                hand_detected = True
                
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks with connections
                    self.mp_drawing.draw_landmarks(
                        display_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # Draw swipe trail
                    self._draw_swipe_trail(display_frame)

                    # Highlight index finger tip
                    index_tip = hand_landmarks.landmark[8]
                    ix = int(index_tip.x * w)
                    iy = int(index_tip.y * h)
                    cv2.circle(display_frame, (ix, iy), 15, (0, 255, 255), -1)
                    cv2.circle(display_frame, (ix, iy), 18, (255, 255, 0), 3)

                    # Swipe detection
                    swipe = self._detect_swipe(index_tip, frame_time)
                    
                    # wrist_lm = hand_landmarks.landmark[0]
                    # wrist = (wrist_lm.x, wrist_lm.y)

                    # hand_dir = self._detect_hand_direction(wrist, frame_time)
                    
                    index_tip_lm = hand_landmarks.landmark[8]
                    finger_pos = (index_tip_lm.x, index_tip_lm.y)
                    hand_dir = self._detect_hand_direction(finger_pos, frame_time)

                    if hand_dir:
                        try:
                            self.out_queue.put_nowait(hand_dir)
                            self.current_gesture = hand_dir.upper()
                            self.gesture_display_time = frame_time
                            print("→ Hand Direction:", hand_dir)
                        except queue.Full:
                            pass

                    if swipe:
                        try:
                            self.out_queue.put_nowait(swipe)
                            self.current_gesture = swipe.upper()
                            self.gesture_display_time = frame_time
                            print(f"→ Swipe: {swipe}")
                        except queue.Full:
                            pass

                    # Fist detection for boost
                    is_fist = self._detect_fist(hand_landmarks)

                    if is_fist and not self.boost_active:
                        if frame_time - self.last_boost_time > self.boost_debounce:
                            self.boost_active = True
                            try:
                                self.out_queue.put_nowait('boost_on')
                                self.current_gesture = "BOOST ON"
                                self.gesture_display_time = frame_time
                                print("→ Boost ON")
                            except queue.Full:
                                pass
                            self.last_boost_time = frame_time

                    elif not is_fist and self.boost_active:
                        if frame_time - self.last_boost_time > self.boost_debounce:
                            self.boost_active = False
                            try:
                                self.out_queue.put_nowait('boost_off')
                                self.current_gesture = "BOOST OFF"
                                self.gesture_display_time = frame_time
                                print("→ Boost OFF")
                            except queue.Full:
                                pass
                            self.last_boost_time = frame_time

            # Draw status overlay
            status_y = 40
            
            # Hand detection status
            status_text = "✓ HAND DETECTED" if hand_detected else "✗ NO HAND"
            status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
            cv2.putText(display_frame, status_text, (10, status_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

            # Current gesture
            if frame_time - self.gesture_display_time < 1.0:
                cv2.putText(display_frame, f"GESTURE: {self.current_gesture}", 
                           (10, status_y + 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

            # Boost status
            if self.boost_active:
                cv2.putText(display_frame, "BOOST ACTIVE", 
                           (10, status_y + 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Buffer size (for debugging)
            cv2.putText(display_frame, f"Trail: {len(self.pos_buffer)}", 
                       (10, h - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Instructions
            cv2.putText(display_frame, "Swipe finger quickly in any direction", 
                       (10, h - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Show frame
            cv2.imshow('Hand Tracking - Gesture Snake', display_frame)
            
            # Handle window events
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                break

            # Control frame rate
            time.sleep(1.0 / VISION_FPS)

        cv2.destroyAllWindows()

    def _detect_hand_direction(self, wrist, frame_time):
        if self.last_finger is None:
            self.last_finger = wrist
            return None
        
        dx = finger[0] - self.last_finger[0]  
        dy = finger[1] - self.last_finger[1]  

        self.last_finger = finger  

        if frame_time - self.last_hand_dir_time < self.hand_dir_debounce:  
            return None  

        threshold = 0.07  

        if abs(dx) > abs(dy):  
            if abs(dx) > threshold:  
                self.last_hand_dir_time = frame_time  
                return "right" if dx > 0 else "left"  
        else:  
            if abs(dy) > threshold:  
                self.last_hand_dir_time = frame_time  
                return "down" if dy > 0 else "up"  

        return None  










# --------------------
# Game Objects
# --------------------
class Food:
    """Food item that snake eats"""

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.pulse = 0

    def draw(self):
        """Draw food with pulsing effect"""
        self.pulse = (self.pulse + 0.1) % (2 * np.pi)
        scale = 1.0 + 0.15 * np.sin(self.pulse)
        size = CELL_SIZE * scale * 0.8

        cx = self.x * CELL_SIZE + CELL_SIZE // 2
        cy = self.y * CELL_SIZE + CELL_SIZE // 2

        arcade.draw_circle_filled(cx, cy, size // 2 + 2, (*COLOR_FOOD, 100))
        arcade.draw_circle_filled(cx, cy, size // 2, COLOR_FOOD)


class Snake:
    """Snake that player controls"""

    def __init__(self, start_x, start_y):
        self.body = [(start_x, start_y)]
        self.direction = (1, 0)
        self.next_direction = (1, 0)
        self.grow_pending = 0
        self.alive = True

    def set_direction(self, new_direction):
        """Set new direction (prevent 180-degree turns)"""
        dx, dy = new_direction

        if (dx + self.direction[0] == 0 and dy + self.direction[1] == 0):
            return

        self.next_direction = new_direction

    def move(self):
        """Move snake one step"""
        if not self.alive:
            return

        self.direction = self.next_direction
        head_x, head_y = self.body[0]
        new_head = (
            (head_x + self.direction[0]) % GRID_SIZE,
            (head_y + self.direction[1]) % GRID_SIZE
        )

        if new_head in self.body:
            self.alive = False
            return

        self.body.insert(0, new_head)

        if self.grow_pending > 0:
            self.grow_pending -= 1
        else:
            self.body.pop()

    def grow(self, segments=3):
        """Make snake grow"""
        self.grow_pending += segments

    def draw(self):
        """Draw snake with gradient and eyes"""
        num_segments = len(self.body)

        for i, (x, y) in enumerate(self.body):
            cx = x * CELL_SIZE + CELL_SIZE // 2
            cy = y * CELL_SIZE + CELL_SIZE // 2

            w = CELL_SIZE - 2
            half = w / 2.0

            left = cx - half
            right = cx + half
            bottom = cy - half
            top = cy + half
            left, right = min(left, right), max(left, right)
            bottom, top = min(bottom, top), max(bottom, top)

            if i == 0:
                arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, COLOR_SNAKE_HEAD)

                eye_size = 3
                eye_offset = 6
                arcade.draw_circle_filled(
                    cx - eye_offset, cy + eye_offset,
                    eye_size, arcade.color.BLACK
                )
                arcade.draw_circle_filled(
                    cx + eye_offset, cy + eye_offset,
                    eye_size, arcade.color.BLACK
                )
            else:
                fade = 1.0 - (i / num_segments) * 0.4
                color = tuple(int(c * fade) for c in COLOR_SNAKE_BODY)
                arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, color)


# --------------------
# Main Game Window
# --------------------
class SnakeGame(arcade.Window):
    """Main game window with gesture control"""

    def __init__(self):
        super().__init__(
            SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE,
            update_rate=1.0 / GAME_FPS
        )
        arcade.set_background_color(COLOR_BACKGROUND)

        self.snake = None
        self.food = None
        self.score = 0
        self.high_score = 0
        self.game_state = "menu"

        self.move_counter = 0
        self.base_move_speed = 8
        self.move_speed = self.base_move_speed
        self.boost_active = False

        self.gesture_queue = queue.Queue(maxsize=GESTURE_QUEUE_MAX)
        self.gesture_detector = GestureDetector(self.gesture_queue)

        print("\n" + "=" * 50)
        print("GESTURE SNAKE GAME - WITH VIDEO FEED")
        print("=" * 50)

    def setup_game(self):
        """Initialize/restart game"""
        mid = GRID_SIZE // 2
        self.snake = Snake(mid, mid)
        self.spawn_food()
        self.score = 0
        self.game_state = "playing"
        self.move_counter = 0
        self.move_speed = self.base_move_speed
        self.boost_active = False

        self.gesture_detector.start()

    def spawn_food(self):
        """Spawn food at random empty location"""
        while True:
            x = np.random.randint(0, GRID_SIZE)
            y = np.random.randint(0, GRID_SIZE)
            if (x, y) not in self.snake.body:
                self.food = Food(x, y)
                break

    def on_draw(self):
        """Render everything"""
        self.clear()

        if self.game_state == "menu":
            self._draw_menu()
        elif self.game_state == "playing":
            self._draw_game()
        elif self.game_state == "game_over":
            self._draw_game_over()

    def _draw_menu(self):
        """Draw start menu"""
        arcade.draw_text(
            "GESTURE SNAKE",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 120,
            COLOR_SNAKE_HEAD, font_size=70,
            anchor_x="center", bold=True
        )

        arcade.draw_text(
            "📹 VIDEO WINDOW SHOWS HAND TRACKING",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 60,
            arcade.color.YELLOW, font_size=24,
            anchor_x="center", bold=True
        )

        arcade.draw_text(
            "👋 Swipe finger to control snake",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20,
            arcade.color.WHITE, font_size=28,
            anchor_x="center"
        )

        arcade.draw_text(
            "✊ Make FIST for 2x BOOST speed",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
            arcade.color.CYAN, font_size=24,
            anchor_x="center"
        )

        arcade.draw_text(
            "Swipe any direction or press SPACE to start",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 70,
            arcade.color.LIGHT_GRAY, font_size=20,
            anchor_x="center"
        )

        if self.high_score > 0:
            arcade.draw_text(
                f"🏆 High Score: {self.high_score}",
                SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 130,
                arcade.color.GOLD, font_size=32,
                anchor_x="center", bold=True
            )

        arcade.draw_text(
            "Fallback: Arrow Keys or WASD",
            SCREEN_WIDTH // 2, 60,
            arcade.color.GRAY, font_size=16,
            anchor_x="center"
        )

    def _draw_game(self):
        """Draw game elements"""
        for x in range(0, SCREEN_WIDTH + CELL_SIZE, CELL_SIZE):
            arcade.draw_line(x, 0, x, SCREEN_HEIGHT, COLOR_GRID, 1)
        for y in range(0, SCREEN_HEIGHT + CELL_SIZE, CELL_SIZE):
            arcade.draw_line(0, y, SCREEN_WIDTH, y, COLOR_GRID, 1)

        if self.food:
            self.food.draw()

        if self.snake:
            self.snake.draw()

        arcade.draw_text(
            f"Score: {self.score}",
            20, SCREEN_HEIGHT - 40,
            arcade.color.WHITE, font_size=28, bold=True
        )

        boost_text = "BOOST: ON ⚡" if self.boost_active else "Boost: off"
        boost_color = arcade.color.YELLOW if self.boost_active else arcade.color.GRAY
        arcade.draw_text(
            boost_text,
            SCREEN_WIDTH - 200, SCREEN_HEIGHT - 40,
            boost_color, font_size=22, bold=self.boost_active
        )

        arcade.draw_text(
            f"Length: {len(self.snake.body)}",
            20, SCREEN_HEIGHT - 75,
            arcade.color.LIGHT_GRAY, font_size=18
        )

    def _draw_game_over(self):
        """Draw game over screen"""
        self._draw_game()

        arcade.draw_lrbt_rectangle_filled(
            0, SCREEN_WIDTH, 0, SCREEN_HEIGHT,
            (*COLOR_BACKGROUND, 220)
        )

        arcade.draw_text(
            "GAME OVER!",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 100,
            arcade.color.RED, font_size=70,
            anchor_x="center", bold=True
        )

        arcade.draw_text(
            f"Final Score: {self.score}",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 30,
            arcade.color.WHITE, font_size=36,
            anchor_x="center"
        )

        arcade.draw_text(
            f"Final Length: {len(self.snake.body)}",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 10,
            arcade.color.LIGHT_GRAY, font_size=24,
            anchor_x="center"
        )

        if self.score == self.high_score and self.score > 0:
            arcade.draw_text(
                "🎉 NEW HIGH SCORE! 🎉",
                SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 60,
                arcade.color.GOLD, font_size=32,
                anchor_x="center", bold=True
            )

        arcade.draw_text(
            "Swipe or press SPACE to play again",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 120,
            arcade.color.YELLOW, font_size=24,
            anchor_x="center"
        )

    def on_update(self, delta_time):
        """Update game logic"""
        gesture_received = None
        while True:
            try:
                gesture = self.gesture_queue.get_nowait()
                gesture_received = gesture

                if gesture == 'boost_on':
                    self.boost_active = True
                elif gesture == 'boost_off':
                    self.boost_active = False
                elif gesture in ('up', 'down', 'left', 'right'):
                    if self.snake:
                        direction_map = {
                            'up': (0, 1),
                            'down': (0, -1),
                            'left': (-1, 0),
                            'right': (1, 0)
                        }
                        self.snake.set_direction(direction_map[gesture])

            except queue.Empty:
                break

        if self.game_state in ('menu', 'game_over'):
            if gesture_received in ('up', 'down', 'left', 'right'):
                self.setup_game()
            return

        if self.game_state != "playing":
            return

        current_speed = max(2, int(self.move_speed / (2 if self.boost_active else 1)))

        self.move_counter += 1
        if self.move_counter >= current_speed:
            self.move_counter = 0
            self.snake.move()

            if not self.snake.alive:
                self.game_state = "game_over"
                if self.score > self.high_score:
                    self.high_score = self.score
                self.gesture_detector.stop()
                return

            if self.snake.body[0] == (self.food.x, self.food.y):
                self.snake.grow(3)
                self.score += 10
                self.spawn_food()

                if self.move_speed > 3:
                    self.move_speed = max(3, self.move_speed - 0.2)

    def on_key_press(self, key, modifiers):
        """Handle keyboard input (fallback)"""
        if self.game_state in ('menu', 'game_over'):
            if key == arcade.key.SPACE:
                self.setup_game()
            return

        if self.game_state == "playing" and self.snake:
            direction_map = {
                arcade.key.UP: (0, 1),
                arcade.key.DOWN: (0, -1),
                arcade.key.LEFT: (-1, 0),
                arcade.key.RIGHT: (1, 0),
                arcade.key.W: (0, 1),
                arcade.key.S: (0, -1),
                arcade.key.A: (-1, 0),
                arcade.key.D: (1, 0),
            }
            if key in direction_map:
                self.snake.set_direction(direction_map[key])

            if key == arcade.key.B:
                self.boost_active = not self.boost_active

    def on_close(self):
        """Cleanup on exit"""
        self.gesture_detector.stop()
        super().on_close()


# --------------------
# Main Entry Point
# --------------------
def main():
    """Launch game"""
    print("\n🎮 Starting Gesture-Controlled Snake Game...")
    print("\n📹 VIDEO WINDOW FEATURES:")
    print("  • Shows your hand with landmarks")
    print("  • Yellow trail shows finger movement")
    print("  • Yellow circle on index fingertip")
    print("  • Gesture detected displays on video")
    print("\nControls:")
    print("  👋 Swipe finger QUICKLY in any direction")
    print("  ✊ Close fist: 2x BOOST speed")
    print("  ⌨️  Fallback: Arrow Keys or WASD")
    print("  [B] Toggle boost (testing)")
    print("  [Q] Close video window")
    print("\n⚠️  Make sure your camera is connected!")
    print("\n💡 TIP: Swipe should be quick and deliberate")
    print("   Move your whole hand, not just wiggling finger")
    print()

    game = SnakeGame()
    arcade.run()


if __name__ == "__main__":
    main()