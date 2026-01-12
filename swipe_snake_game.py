
"""
High-Performance Gesture-Controlled Snake Game
Fixed and optimized for Arcade 2.6+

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
GRID_SIZE = 40  # Larger grid for bigger playing field
CELL_SIZE = 20

# Colors
COLOR_BACKGROUND = (15, 23, 42)  # Dark slate
COLOR_SNAKE_HEAD = (16, 185, 129)  # Emerald
COLOR_SNAKE_BODY = (52, 211, 153)  # Light emerald
COLOR_FOOD = (239, 68, 68)  # Red
COLOR_GRID = (30, 41, 59)  # Slate gray

# Performance Settings
VISION_FPS = 20
GAME_FPS = 60
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240
GESTURE_QUEUE_MAX = 10


# --------------------
# Gesture Detector (Threaded)
# --------------------
class GestureDetector:
    """
    Runs MediaPipe hand tracking in separate thread.
    Detects:
    - Swipe gestures (up/down/left/right)
    - Fist detection for speed boost
    """

    def __init__(self, out_queue, camera_index=1):
        self.out_queue = out_queue
        self.camera_index = camera_index
        self.running = False
        self.thread = None

        # MediaPipe setup (CPU-optimized)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=0  # Fastest for CPU
        )

        # Swipe detection buffer
        self.pos_buffer = deque(maxlen=10)
        self.last_swipe_time = 0.0
        self.swipe_debounce = 0.25  # seconds

        # Fist detection
        self.boost_active = False
        self.last_boost_time = 0.0
        self.boost_debounce = 0.2

        self.cap = None

    def start(self):
        """Start gesture detection thread"""
        self.running = True

        # Try to open camera
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Warning: Camera {self.camera_index} not available, trying camera 0")
            self.cap = cv2.VideoCapture(0)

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
        print("✓ Gesture detection started")

    def stop(self):
        """Stop gesture detection thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        self.hands.close()
        print("✓ Gesture detection stopped")

    def _detect_swipe(self, landmark):
        """Detect swipe from index finger movement"""
        cur_time = time.time()
        self.pos_buffer.append({
            'x': landmark.x,
            'y': landmark.y,
            't': cur_time
        })

        if len(self.pos_buffer) < 5:
            return None

        if cur_time - self.last_swipe_time < self.swipe_debounce:
            return None

        # Calculate velocity
        start = self.pos_buffer[0]
        end = self.pos_buffer[-1]
        dx = end['x'] - start['x']
        dy = end['y'] - start['y']
        dt = end['t'] - start['t']

        if dt <= 0:
            return None

        vx = dx / dt
        vy = dy / dt
        speed = np.sqrt(vx * vx + vy * vy)

        # Speed threshold
        if speed < 1.2:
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
        """
        Detect closed fist by measuring finger spread.
        Closed fist = all fingertips close to wrist
        """
        wrist = landmarks.landmark[0]
        fingertip_indices = [8, 12, 16, 20]  # Index, middle, ring, pinky tips

        distances = []
        for idx in fingertip_indices:
            tip = landmarks.landmark[idx]
            dist = np.hypot(tip.x - wrist.x, tip.y - wrist.y)
            distances.append(dist)

        avg_dist = np.mean(distances)

        # Threshold: closed fist has avg distance < 0.12
        return avg_dist < 0.12

    def _detection_loop(self):
        """Main detection loop"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame
            results = self.hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Swipe detection
                    index_tip = hand_landmarks.landmark[8]
                    swipe = self._detect_swipe(index_tip)

                    if swipe:
                        try:
                            self.out_queue.put_nowait(swipe)
                            print(f"→ Swipe: {swipe}")
                        except queue.Full:
                            pass

                    # Fist detection for boost
                    is_fist = self._detect_fist(hand_landmarks)
                    now = time.time()

                    if is_fist and not self.boost_active:
                        if now - self.last_boost_time > self.boost_debounce:
                            self.boost_active = True
                            try:
                                self.out_queue.put_nowait('boost_on')
                                print("→ Boost ON")
                            except queue.Full:
                                pass
                            self.last_boost_time = now

                    elif not is_fist and self.boost_active:
                        if now - self.last_boost_time > self.boost_debounce:
                            self.boost_active = False
                            try:
                                self.out_queue.put_nowait('boost_off')
                                print("→ Boost OFF")
                            except queue.Full:
                                pass
                            self.last_boost_time = now

            # Control frame rate
            time.sleep(1.0 / VISION_FPS)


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

        # Glow effect
        arcade.draw_circle_filled(cx, cy, size // 2 + 2, (*COLOR_FOOD, 100))
        arcade.draw_circle_filled(cx, cy, size // 2, COLOR_FOOD)


class Snake:
    """Snake that player controls"""

    def __init__(self, start_x, start_y):
        self.body = [(start_x, start_y)]
        self.direction = (1, 0)  # Start moving right
        self.next_direction = (1, 0)
        self.grow_pending = 0
        self.alive = True

    def set_direction(self, new_direction):
        """Set new direction (prevent 180-degree turns)"""
        dx, dy = new_direction

        # Can't reverse direction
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

        # Check self-collision
        if new_head in self.body:
            self.alive = False
            return

        self.body.insert(0, new_head)

        # Handle growth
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

            # compute half-size once
            w = CELL_SIZE - 2
            half = w / 2.0

            # compute l/r/t/b and enforce ordering to avoid ValueError
            left = cx - half
            right = cx + half
            bottom = cy - half
            top = cy + half
            left, right = min(left, right), max(left, right)
            bottom, top = min(bottom, top), max(bottom, top)

            if i == 0:
                # Head - brighter
                # Use lrtb rectangle (left, right, top, bottom, color)
                arcade.draw_lrbt_rectangle_filled(left, right, bottom,top, COLOR_SNAKE_HEAD)

                # Eyes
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
                # Body - gradient fade
                fade = 1.0 - (i / num_segments) * 0.4
                color = tuple(int(c * fade) for c in COLOR_SNAKE_BODY)

                arcade.draw_lrbt_rectangle_filled(left, right,  bottom, top,color)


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

        # Game state
        self.snake = None
        self.food = None
        self.score = 0
        self.high_score = 0
        self.game_state = "menu"  # menu, playing, game_over

        # Movement timing
        self.move_counter = 0
        self.base_move_speed = 8  # frames between moves
        self.move_speed = self.base_move_speed
        self.boost_active = False

        # Gesture detection
        self.gesture_queue = queue.Queue(maxsize=GESTURE_QUEUE_MAX)
        self.gesture_detector = GestureDetector(self.gesture_queue)

        print("\n" + "=" * 50)
        print("GESTURE SNAKE GAME")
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

        # Start gesture detection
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
            "👋 Swipe finger to control snake",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 40,
            arcade.color.WHITE, font_size=28,
            anchor_x="center"
        )

        arcade.draw_text(
            "✊ Make FIST for 2x BOOST speed",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
            arcade.color.YELLOW, font_size=24,
            anchor_x="center"
        )

        arcade.draw_text(
            "Swipe any direction or press SPACE to start",
            SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 50,
            arcade.color.LIGHT_GRAY, font_size=20,
            anchor_x="center"
        )

        if self.high_score > 0:
            arcade.draw_text(
                f"🏆 High Score: {self.high_score}",
                SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 110,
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
        # Draw grid
        for x in range(0, SCREEN_WIDTH + CELL_SIZE, CELL_SIZE):
            arcade.draw_line(
                x, 0, x, SCREEN_HEIGHT,
                COLOR_GRID, 1
            )
        for y in range(0, SCREEN_HEIGHT + CELL_SIZE, CELL_SIZE):
            arcade.draw_line(
                0, y, SCREEN_WIDTH, y,
                COLOR_GRID, 1
            )

        # Draw food
        if self.food:
            self.food.draw()

        # Draw snake
        if self.snake:
            self.snake.draw()

        # Draw UI
        arcade.draw_text(
            f"Score: {self.score}",
            20, SCREEN_HEIGHT - 40,
            arcade.color.WHITE, font_size=28, bold=True
        )

        # Boost indicator
        boost_text = "BOOST: ON ⚡" if self.boost_active else "Boost: off"
        boost_color = arcade.color.YELLOW if self.boost_active else arcade.color.GRAY
        arcade.draw_text(
            boost_text,
            SCREEN_WIDTH - 200, SCREEN_HEIGHT - 40,
            boost_color, font_size=22, bold=self.boost_active
        )

        # Length indicator
        arcade.draw_text(
            f"Length: {len(self.snake.body)}",
            20, SCREEN_HEIGHT - 75,
            arcade.color.LIGHT_GRAY, font_size=18
        )

    def _draw_game_over(self):
        """Draw game over screen"""
        # Draw faded game
        self._draw_game()

        # Overlay
        arcade.draw_lrbt_rectangle_filled(
            0, SCREEN_WIDTH,  0,SCREEN_HEIGHT,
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
        # Process gesture queue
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

        # Start game from menu/game over with swipe
        if self.game_state in ('menu', 'game_over'):
            if gesture_received in ('up', 'down', 'left', 'right'):
                self.setup_game()
            return

        if self.game_state != "playing":
            return

        # Calculate movement speed (boost doubles speed)
        current_speed = max(2, int(self.move_speed / (2 if self.boost_active else 1)))

        # Move snake at controlled rate
        self.move_counter += 1
        if self.move_counter >= current_speed:
            self.move_counter = 0
            self.snake.move()

            # Check if dead
            if not self.snake.alive:
                self.game_state = "game_over"
                if self.score > self.high_score:
                    self.high_score = self.score
                self.gesture_detector.stop()
                return

            # Check food collision
            if self.snake.body[0] == (self.food.x, self.food.y):
                self.snake.grow(3)
                self.score += 10
                self.spawn_food()

                # Gradually increase speed
                if self.move_speed > 3:
                    self.move_speed = max(3, self.move_speed - 0.2)

    def on_key_press(self, key, modifiers):
        """Handle keyboard input (fallback)"""
        # Menu/restart
        if self.game_state in ('menu', 'game_over'):
            if key == arcade.key.SPACE:
                self.setup_game()
            return

        # Game controls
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

            # Manual boost toggle (for testing)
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
    print("\nControls:")
    print("  👋 Swipe finger: UP/DOWN/LEFT/RIGHT")
    print("  ✊ Close fist: 2x BOOST speed")
    print("  ⌨️  Fallback: Arrow Keys or WASD")
    print("  [B] Toggle boost (testing)")
    print("\n⚠️  Make sure your camera is connected!")
    print()

    game = SnakeGame()
    arcade.run()


if __name__ == "__main__":
    main()



# """
# High-Performance Gesture-Controlled Snake Game
# Fixed and optimized for Arcade 2.6+

# Requirements:
#     pip install arcade opencv-python mediapipe numpy

# Run:
#     python gesture_snake.py
# """

# import arcade
# import cv2
# import mediapipe as mp
# import numpy as np
# import threading
# import queue
# import time
# from collections import deque

# # --------------------
# # Game Constants
# # --------------------
# SCREEN_WIDTH = 1200
# SCREEN_HEIGHT = 800
# SCREEN_TITLE = "Gesture Snake - Swipe to Control!"
# GRID_SIZE = 40  # Larger grid for bigger playing field
# CELL_SIZE = 20

# # Colors
# COLOR_BACKGROUND = (15, 23, 42)  # Dark slate
# COLOR_SNAKE_HEAD = (16, 185, 129)  # Emerald
# COLOR_SNAKE_BODY = (52, 211, 153)  # Light emerald
# COLOR_FOOD = (239, 68, 68)  # Red
# COLOR_GRID = (30, 41, 59)  # Slate gray

# # Performance Settings
# VISION_FPS = 20
# GAME_FPS = 60
# CAMERA_WIDTH = 320
# CAMERA_HEIGHT = 240
# GESTURE_QUEUE_MAX = 10


# # --------------------
# # Gesture Detector (Threaded)
# # --------------------
# class GestureDetector:
#     """
#     Runs MediaPipe hand tracking in separate thread.
#     Detects:
#     - Swipe gestures (up/down/left/right)
#     - Fist detection for speed boost
#     """
    
#     def __init__(self, out_queue, camera_index=1):
#         self.out_queue = out_queue
#         self.camera_index = camera_index
#         self.running = False
#         self.thread = None
        
#         # MediaPipe setup (CPU-optimized)
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(
#             static_image_mode=False,
#             max_num_hands=1,
#             min_detection_confidence=0.5,
#             min_tracking_confidence=0.5,
#             model_complexity=0  # Fastest for CPU
#         )
        
#         # Swipe detection buffer
#         self.pos_buffer = deque(maxlen=10)
#         self.last_swipe_time = 0.0
#         self.swipe_debounce = 0.25  # seconds
        
#         # Fist detection
#         self.boost_active = False
#         self.last_boost_time = 0.0
#         self.boost_debounce = 0.2
        
#         self.cap = None
        
#     def start(self):
#         """Start gesture detection thread"""
#         self.running = True
        
#         # Try to open camera
#         self.cap = cv2.VideoCapture(self.camera_index)
#         if not self.cap.isOpened():
#             print(f"Warning: Camera {self.camera_index} not available, trying camera 0")
#             self.cap = cv2.VideoCapture(0)
            
#         if not self.cap.isOpened():
#             print("ERROR: No camera available!")
#             return
            
#         # Set camera properties
#         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
#         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
#         self.cap.set(cv2.CAP_PROP_FPS, VISION_FPS)
        
#         # Start thread
#         self.thread = threading.Thread(target=self._detection_loop, daemon=True)
#         self.thread.start()
#         print("✓ Gesture detection started")
        
#     def stop(self):
#         """Stop gesture detection thread"""
#         self.running = False
#         if self.thread:
#             self.thread.join(timeout=1.0)
#         if self.cap:
#             self.cap.release()
#         self.hands.close()
#         print("✓ Gesture detection stopped")
        
#     def _detect_swipe(self, landmark):
#         """Detect swipe from index finger movement"""
#         cur_time = time.time()
#         self.pos_buffer.append({
#             'x': landmark.x,
#             'y': landmark.y,
#             't': cur_time
#         })
        
#         if len(self.pos_buffer) < 5:
#             return None
            
#         if cur_time - self.last_swipe_time < self.swipe_debounce:
#             return None
            
#         # Calculate velocity
#         start = self.pos_buffer[0]
#         end = self.pos_buffer[-1]
#         dx = end['x'] - start['x']
#         dy = end['y'] - start['y']
#         dt = end['t'] - start['t']
        
#         if dt <= 0:
#             return None
            
#         vx = dx / dt
#         vy = dy / dt
#         speed = np.sqrt(vx * vx + vy * vy)
        
#         # Speed threshold
#         if speed < 1.2:
#             return None
            
#         # Determine direction
#         if abs(dx) > abs(dy):
#             gesture = 'right' if dx > 0 else 'left'
#         else:
#             gesture = 'down' if dy > 0 else 'up'
            
#         self.last_swipe_time = cur_time
#         self.pos_buffer.clear()
#         return gesture
        
#     def _detect_fist(self, landmarks):
#         """
#         Detect closed fist by measuring finger spread.
#         Closed fist = all fingertips close to wrist
#         """
#         wrist = landmarks.landmark[0]
#         fingertip_indices = [8, 12, 16, 20]  # Index, middle, ring, pinky tips
        
#         distances = []
#         for idx in fingertip_indices:
#             tip = landmarks.landmark[idx]
#             dist = np.hypot(tip.x - wrist.x, tip.y - wrist.y)
#             distances.append(dist)
            
#         avg_dist = np.mean(distances)
        
#         # Threshold: closed fist has avg distance < 0.12
#         return avg_dist < 0.12
        
#     def _detection_loop(self):
#         """Main detection loop"""
#         while self.running:
#             ret, frame = self.cap.read()
#             if not ret:
#                 time.sleep(0.05)
#                 continue
                
#             # Mirror for natural interaction
#             frame = cv2.flip(frame, 1)
            
#             # Convert to RGB for MediaPipe
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
#             # Process frame
#             results = self.hands.process(rgb_frame)
            
#             if results.multi_hand_landmarks:
#                 for hand_landmarks in results.multi_hand_landmarks:
#                     # Swipe detection
#                     index_tip = hand_landmarks.landmark[8]
#                     swipe = self._detect_swipe(index_tip)
                    
#                     if swipe:
#                         try:
#                             self.out_queue.put_nowait(swipe)
#                             print(f"→ Swipe: {swipe}")
#                         except queue.Full:
#                             pass
                            
#                     # Fist detection for boost
#                     is_fist = self._detect_fist(hand_landmarks)
#                     now = time.time()
                    
#                     if is_fist and not self.boost_active:
#                         if now - self.last_boost_time > self.boost_debounce:
#                             self.boost_active = True
#                             try:
#                                 self.out_queue.put_nowait('boost_on')
#                                 print("→ Boost ON")
#                             except queue.Full:
#                                 pass
#                             self.last_boost_time = now
                            
#                     elif not is_fist and self.boost_active:
#                         if now - self.last_boost_time > self.boost_debounce:
#                             self.boost_active = False
#                             try:
#                                 self.out_queue.put_nowait('boost_off')
#                                 print("→ Boost OFF")
#                             except queue.Full:
#                                 pass
#                             self.last_boost_time = now
                            
#             # Control frame rate
#             time.sleep(1.0 / VISION_FPS)


# # --------------------
# # Game Objects
# # --------------------
# class Food:
#     """Food item that snake eats"""
    
#     def __init__(self, x, y):
#         self.x = x
#         self.y = y
#         self.pulse = 0
        
#     def draw(self):
#         """Draw food with pulsing effect"""
#         self.pulse = (self.pulse + 0.1) % (2 * np.pi)
#         scale = 1.0 + 0.15 * np.sin(self.pulse)
#         size = CELL_SIZE * scale * 0.8
        
#         cx = self.x * CELL_SIZE + CELL_SIZE // 2
#         cy = self.y * CELL_SIZE + CELL_SIZE // 2
        
#         # Glow effect
#         arcade.draw_circle_filled(cx, cy, size // 2 + 2, (*COLOR_FOOD, 100))
#         arcade.draw_circle_filled(cx, cy, size // 2, COLOR_FOOD)


# class Snake:
#     """Snake that player controls"""
    
#     def __init__(self, start_x, start_y):
#         self.body = [(start_x, start_y)]
#         self.direction = (1, 0)  # Start moving right
#         self.next_direction = (1, 0)
#         self.grow_pending = 0
#         self.alive = True
        
#     def set_direction(self, new_direction):
#         """Set new direction (prevent 180-degree turns)"""
#         dx, dy = new_direction
        
#         # Can't reverse direction
#         if (dx + self.direction[0] == 0 and dy + self.direction[1] == 0):
#             return
            
#         self.next_direction = new_direction
        
#     def move(self):
#         """Move snake one step"""
#         if not self.alive:
#             return
            
#         self.direction = self.next_direction
#         head_x, head_y = self.body[0]
#         new_head = (
#             (head_x + self.direction[0]) % GRID_SIZE,
#             (head_y + self.direction[1]) % GRID_SIZE
#         )
        
#         # Check self-collision
#         if new_head in self.body:
#             self.alive = False
#             return
            
#         self.body.insert(0, new_head)
        
#         # Handle growth
#         if self.grow_pending > 0:
#             self.grow_pending -= 1
#         else:
#             self.body.pop()
            
#     def grow(self, segments=3):
#         """Make snake grow"""
#         self.grow_pending += segments
        
#     def draw(self):
#         """Draw snake with gradient and eyes"""
#         num_segments = len(self.body)
        
#         for i, (x, y) in enumerate(self.body):
#             cx = x * CELL_SIZE + CELL_SIZE // 2
#             cy = y * CELL_SIZE + CELL_SIZE // 2
            
#             if i == 0:
#                 # Head - brighter
#                 arcade.draw_lrbt_rectangle_filled(
#                     cx, cy, CELL_SIZE - 2, CELL_SIZE - 2,
#                     COLOR_SNAKE_HEAD
#                 )
                
#                 # Eyes
#                 eye_size = 3
#                 eye_offset = 6
#                 arcade.draw_circle_filled(
#                     cx - eye_offset, cy + eye_offset,
#                     eye_size, arcade.color.BLACK
#                 )
#                 arcade.draw_circle_filled(
#                     cx + eye_offset, cy + eye_offset,
#                     eye_size, arcade.color.BLACK
#                 )
#             else:
#                 # Body - gradient fade
#                 fade = 1.0 - (i / num_segments) * 0.4
#                 color = tuple(int(c * fade) for c in COLOR_SNAKE_BODY)
                
#                 arcade.draw_lrbt_rectangle_filled(
#                     cx, cy, CELL_SIZE - 2, CELL_SIZE - 2,
#                     color
#                 )


# # --------------------
# # Main Game Window
# # --------------------
# class SnakeGame(arcade.Window):
#     """Main game window with gesture control"""
    
#     def __init__(self):
#         super().__init__(
#             SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE,
#             update_rate=1.0 / GAME_FPS
#         )
#         arcade.set_background_color(COLOR_BACKGROUND)
        
#         # Game state
#         self.snake = None
#         self.food = None
#         self.score = 0
#         self.high_score = 0
#         self.game_state = "menu"  # menu, playing, game_over
        
#         # Movement timing
#         self.move_counter = 0
#         self.base_move_speed = 8  # frames between moves
#         self.move_speed = self.base_move_speed
#         self.boost_active = False
        
#         # Gesture detection
#         self.gesture_queue = queue.Queue(maxsize=GESTURE_QUEUE_MAX)
#         self.gesture_detector = GestureDetector(self.gesture_queue)
        
#         print("\n" + "="*50)
#         print("GESTURE SNAKE GAME")
#         print("="*50)
        
#     def setup_game(self):
#         """Initialize/restart game"""
#         mid = GRID_SIZE // 2
#         self.snake = Snake(mid, mid)
#         self.spawn_food()
#         self.score = 0
#         self.game_state = "playing"
#         self.move_counter = 0
#         self.move_speed = self.base_move_speed
#         self.boost_active = False
        
#         # Start gesture detection
#         self.gesture_detector.start()
        
#     def spawn_food(self):
#         """Spawn food at random empty location"""
#         while True:
#             x = np.random.randint(0, GRID_SIZE)
#             y = np.random.randint(0, GRID_SIZE)
#             if (x, y) not in self.snake.body:
#                 self.food = Food(x, y)
#                 break
                
#     def on_draw(self):
#         """Render everything"""
#         self.clear()
        
#         if self.game_state == "menu":
#             self._draw_menu()
#         elif self.game_state == "playing":
#             self._draw_game()
#         elif self.game_state == "game_over":
#             self._draw_game_over()
            
#     def _draw_menu(self):
#         """Draw start menu"""
#         arcade.draw_text(
#             "GESTURE SNAKE",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 120,
#             COLOR_SNAKE_HEAD, font_size=70,
#             anchor_x="center", bold=True
#         )
        
#         arcade.draw_text(
#             "👋 Swipe finger to control snake",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 40,
#             arcade.color.WHITE, font_size=28,
#             anchor_x="center"
#         )
        
#         arcade.draw_text(
#             "✊ Make FIST for 2x BOOST speed",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
#             arcade.color.YELLOW, font_size=24,
#             anchor_x="center"
#         )
        
#         arcade.draw_text(
#             "Swipe any direction or press SPACE to start",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 50,
#             arcade.color.LIGHT_GRAY, font_size=20,
#             anchor_x="center"
#         )
        
#         if self.high_score > 0:
#             arcade.draw_text(
#                 f"🏆 High Score: {self.high_score}",
#                 SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 110,
#                 arcade.color.GOLD, font_size=32,
#                 anchor_x="center", bold=True
#             )
            
#         arcade.draw_text(
#             "Fallback: Arrow Keys or WASD",
#             SCREEN_WIDTH // 2, 60,
#             arcade.color.GRAY, font_size=16,
#             anchor_x="center"
#         )
        
#     def _draw_game(self):
#         """Draw game elements"""
#         # Draw grid
#         for x in range(0, SCREEN_WIDTH + CELL_SIZE, CELL_SIZE):
#             arcade.draw_line(
#                 x, 0, x, SCREEN_HEIGHT,
#                 COLOR_GRID, 1
#             )
#         for y in range(0, SCREEN_HEIGHT + CELL_SIZE, CELL_SIZE):
#             arcade.draw_line(
#                 0, y, SCREEN_WIDTH, y,
#                 COLOR_GRID, 1
#             )
            
#         # Draw food
#         if self.food:
#             self.food.draw()
            
#         # Draw snake
#         if self.snake:
#             self.snake.draw()
            
#         # Draw UI
#         arcade.draw_text(
#             f"Score: {self.score}",
#             20, SCREEN_HEIGHT - 40,
#             arcade.color.WHITE, font_size=28, bold=True
#         )
        
#         # Boost indicator
#         boost_text = "BOOST: ON ⚡" if self.boost_active else "Boost: off"
#         boost_color = arcade.color.YELLOW if self.boost_active else arcade.color.GRAY
#         arcade.draw_text(
#             boost_text,
#             SCREEN_WIDTH - 200, SCREEN_HEIGHT - 40,
#             boost_color, font_size=22, bold=self.boost_active
#         )
        
#         # Length indicator
#         arcade.draw_text(
#             f"Length: {len(self.snake.body)}",
#             20, SCREEN_HEIGHT - 75,
#             arcade.color.LIGHT_GRAY, font_size=18
#         )
        
#     def _draw_game_over(self):
#         """Draw game over screen"""
#         # Draw faded game
#         self._draw_game()
        
#         # Overlay
#         arcade.draw_lrbt_rectangle_filled(
#             0, SCREEN_WIDTH, SCREEN_HEIGHT, 0,
#             (*COLOR_BACKGROUND, 220)
#         )
        
#         arcade.draw_text(
#             "GAME OVER!",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 100,
#             arcade.color.RED, font_size=70,
#             anchor_x="center", bold=True
#         )
        
#         arcade.draw_text(
#             f"Final Score: {self.score}",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 30,
#             arcade.color.WHITE, font_size=36,
#             anchor_x="center"
#         )
        
#         arcade.draw_text(
#             f"Final Length: {len(self.snake.body)}",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 10,
#             arcade.color.LIGHT_GRAY, font_size=24,
#             anchor_x="center"
#         )
        
#         if self.score == self.high_score and self.score > 0:
#             arcade.draw_text(
#                 "🎉 NEW HIGH SCORE! 🎉",
#                 SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 60,
#                 arcade.color.GOLD, font_size=32,
#                 anchor_x="center", bold=True
#             )
            
#         arcade.draw_text(
#             "Swipe or press SPACE to play again",
#             SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 120,
#             arcade.color.YELLOW, font_size=24,
#             anchor_x="center"
#         )
        
#     def on_update(self, delta_time):
#         """Update game logic"""
#         # Process gesture queue
#         gesture_received = None
#         while True:
#             try:
#                 gesture = self.gesture_queue.get_nowait()
#                 gesture_received = gesture
                
#                 if gesture == 'boost_on':
#                     self.boost_active = True
#                 elif gesture == 'boost_off':
#                     self.boost_active = False
#                 elif gesture in ('up', 'down', 'left', 'right'):
#                     if self.snake:
#                         direction_map = {
#                             'up': (0, 1),
#                             'down': (0, -1),
#                             'left': (-1, 0),
#                             'right': (1, 0)
#                         }
#                         self.snake.set_direction(direction_map[gesture])
                        
#             except queue.Empty:
#                 break
                
#         # Start game from menu/game over with swipe
#         if self.game_state in ('menu', 'game_over'):
#             if gesture_received in ('up', 'down', 'left', 'right'):
#                 self.setup_game()
#             return
            
#         if self.game_state != "playing":
#             return
            
#         # Calculate movement speed (boost doubles speed)
#         current_speed = max(2, int(self.move_speed / (2 if self.boost_active else 1)))
        
#         # Move snake at controlled rate
#         self.move_counter += 1
#         if self.move_counter >= current_speed:
#             self.move_counter = 0
#             self.snake.move()
            
#             # Check if dead
#             if not self.snake.alive:
#                 self.game_state = "game_over"
#                 if self.score > self.high_score:
#                     self.high_score = self.score
#                 self.gesture_detector.stop()
#                 return
                
#             # Check food collision
#             if self.snake.body[0] == (self.food.x, self.food.y):
#                 self.snake.grow(3)
#                 self.score += 10
#                 self.spawn_food()
                
#                 # Gradually increase speed
#                 if self.move_speed > 3:
#                     self.move_speed = max(3, self.move_speed - 0.2)
                    
#     def on_key_press(self, key, modifiers):
#         """Handle keyboard input (fallback)"""
#         # Menu/restart
#         if self.game_state in ('menu', 'game_over'):
#             if key == arcade.key.SPACE:
#                 self.setup_game()
#             return
            
#         # Game controls
#         if self.game_state == "playing" and self.snake:
#             direction_map = {
#                 arcade.key.UP: (0, 1),
#                 arcade.key.DOWN: (0, -1),
#                 arcade.key.LEFT: (-1, 0),
#                 arcade.key.RIGHT: (1, 0),
#                 arcade.key.W: (0, 1),
#                 arcade.key.S: (0, -1),
#                 arcade.key.A: (-1, 0),
#                 arcade.key.D: (1, 0),
#             }
#             if key in direction_map:
#                 self.snake.set_direction(direction_map[key])
                
#             # Manual boost toggle (for testing)
#             if key == arcade.key.B:
#                 self.boost_active = not self.boost_active
                
#     def on_close(self):
#         """Cleanup on exit"""
#         self.gesture_detector.stop()
#         super().on_close()


# # --------------------
# # Main Entry Point
# # --------------------
# def main():
#     """Launch game"""
#     print("\n🎮 Starting Gesture-Controlled Snake Game...")
#     print("\nControls:")
#     print("  👋 Swipe finger: UP/DOWN/LEFT/RIGHT")
#     print("  ✊ Close fist: 2x BOOST speed")
#     print("  ⌨️  Fallback: Arrow Keys or WASD")
#     print("  [B] Toggle boost (testing)")
#     print("\n⚠️  Make sure your camera is connected!")
#     print()
    
#     game = SnakeGame()
#     arcade.run()


# if __name__ == "__main__":
#     main()

# # """
# # Gesture-controlled Snake (Arcade 3.0 Shapes API)
# # Requirements:
# #     pip install arcade==3.0.0 mediapipe opencv-python numpy
# # Run:
# #     python swipe_snake_game.py
# # """
# # import arcade
# # import cv2
# # import mediapipe as mp
# # import numpy as np
# # import threading
# # import queue
# # import time
# # from collections import deque
# # # from arcade.shape_list import ShapeElementList



# # # --------------------
# # # Game constants
# # # --------------------
# # SCREEN_WIDTH = 1200
# # SCREEN_HEIGHT = 800
# # SCREEN_TITLE = "Gesture Snake - Shapes API (Arcade 3.0)"
# # GRID_SIZE = 30
# # CELL_SIZE = 20

# # # Colors
# # COLOR_BACKGROUND = arcade.color.DARK_SLATE_GRAY
# # COLOR_SNAKE_HEAD = arcade.color.LIME_GREEN
# # COLOR_SNAKE_BODY = arcade.color.GREEN
# # COLOR_FOOD = arcade.color.RED
# # COLOR_GRID = (50, 60, 70)

# # # Performance / camera
# # VISION_FPS = 20
# # GAME_FPS = 60
# # CAMERA_WIDTH = 320
# # CAMERA_HEIGHT = 240

# # # Gesture queue size
# # GESTURE_QUEUE_MAX = 6

# # # --------------------
# # # Gesture Detector (threaded)
# # # --------------------
# # class GestureDetector:
# #     """
# #     Runs MediaPipe hands in a thread, detects swipe gestures and a simple fist-closed 'boost' signal.
# #     Sends messages to a queue:
# #       - 'up'/'down'/'left'/'right'
# #       - 'boost_on' / 'boost_off' (fist close => boost)
# #     """
# #     def __init__(self, out_queue, camera_index=1):
# #         self.out_queue = out_queue
# #         self.camera_index = camera_index
# #         self.running = False
# #         self.thread = None

# #         # MediaPipe hands (fast config for CPU)
# #         self.mp_hands = mp.solutions.hands
# #         self.hands = self.mp_hands.Hands(
# #             static_image_mode=False,
# #             max_num_hands=1,
# #             min_detection_confidence=0.55,
# #             min_tracking_confidence=0.5,
# #             model_complexity=0  # fastest CPU model
# #         )

# #         # buffer for swipe detection
# #         self.pos_buffer = deque(maxlen=10)
# #         self.last_swipe_time = 0.0
# #         self.swipe_debounce = 0.28  # seconds

# #         # simple fist detection variables
# #         self.boost_active = False
# #         self.boost_debounce = 0.25
# #         self.last_boost_time = 0.0

# #         # camera handle (set in start)
# #         self.cap = None

# #     def start(self):
# #         self.running = True
# #         # Try camera index, fallback to 0
# #         self.cap = cv2.VideoCapture(self.camera_index)
# #         if not self.cap.isOpened():
# #             # fallback: try index 0
# #             self.cap = cv2.VideoCapture(1)
# #         # set properties where possible
# #         try:
# #             self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
# #             self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
# #             self.cap.set(cv2.CAP_PROP_FPS, VISION_FPS)
# #         except Exception:
# #             pass

# #         self.thread = threading.Thread(target=self._loop, daemon=True)
# #         self.thread.start()

# #     def stop(self):
# #         self.running = False
# #         if self.thread:
# #             self.thread.join(timeout=1.0)
# #         if self.cap:
# #             try:
# #                 self.cap.release()
# #             except Exception:
# #                 pass
# #         # release mp resources
# #         try:
# #             self.hands.close()
# #         except Exception:
# #             pass

# #     def _detect_swipe(self, lm):
# #         """Return 'up'/'down'/'left'/'right' or None based on index finger motion"""
# #         # index finger tip landmark 8
# #         cur_time = time.time()
# #         self.pos_buffer.append({'x': lm.x, 'y': lm.y, 't': cur_time})

# #         if len(self.pos_buffer) < 5:
# #             return None

# #         if cur_time - self.last_swipe_time < self.swipe_debounce:
# #             return None

# #         start = self.pos_buffer[0]
# #         end = self.pos_buffer[-1]
# #         dx = end['x'] - start['x']
# #         dy = end['y'] - start['y']
# #         dt = end['t'] - start['t']
# #         if dt <= 0:
# #             return None

# #         vx = dx / dt
# #         vy = dy / dt
# #         speed = np.sqrt(vx * vx + vy * vy)

# #         # threshold tuned for webcam normalized coords
# #         if speed < 1.5:
# #             return None

# #         if abs(dx) > abs(dy):
# #             gesture = 'right' if dx > 0 else 'left'
# #         else:
# #             gesture = 'down' if dy > 0 else 'up'

# #         self.last_swipe_time = cur_time
# #         self.pos_buffer.clear()
# #         return gesture

# #     def _detect_fist(self, landmarks):
# #         """
# #         Rough fist detection:
# #         - compute average distance from finger tips (8, 12, 16, 20) to wrist (0)
# #         - if distances are below a threshold -> fist (boost_on)
# #         - else -> boost_off
# #         """
# #         wrist = landmarks.landmark[0]
# #         tips_idx = [8, 12, 16, 20]
# #         dists = []
# #         for i in tips_idx:
# #             lm = landmarks.landmark[i]
# #             d = np.hypot(lm.x - wrist.x, lm.y - wrist.y)
# #             dists.append(d)
# #         avg = float(np.mean(dists))
# #         # threshold tuned empirically in normalized coords
# #         # when hand open average tends to be ~0.2-0.4; when closed ~0.05-0.12
# #         if avg < 0.10:
# #             return True
# #         return False

# #     def _loop(self):
# #         while self.running:
# #             ret, frame = self.cap.read() if self.cap is not None else (False, None)
# #             if not ret or frame is None:
# #                 time.sleep(0.05)
# #                 continue

# #             # mirror
# #             frame = cv2.flip(frame, 1)
# #             rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #             results = self.hands.process(rgb)
# #             if results.multi_hand_landmarks:
# #                 for hand_landmarks in results.multi_hand_landmarks:
# #                     # swipe detection using index tip
# #                     idx = hand_landmarks.landmark[8]
# #                     swipe = self._detect_swipe(idx)
# #                     if swipe:
# #                         try:
# #                             self.out_queue.put_nowait(swipe)
# #                         except queue.Full:
# #                             pass

# #                     # fist/boost detection
# #                     is_fist = self._detect_fist(hand_landmarks)
# #                     now = time.time()
# #                     if is_fist and (now - self.last_boost_time) > self.boost_debounce:
# #                         if not self.boost_active:
# #                             self.boost_active = True
# #                             try:
# #                                 self.out_queue.put_nowait('boost_on')
# #                             except queue.Full:
# #                                 pass
# #                             self.last_boost_time = now
# #                     elif (not is_fist) and self.boost_active and (now - self.last_boost_time) > self.boost_debounce:
# #                         # release boost
# #                         self.boost_active = False
# #                         try:
# #                             self.out_queue.put_nowait('boost_off')
# #                         except queue.Full:
# #                             pass
# #                         self.last_boost_time = now

# #             # regulate vision FPS
# #             time.sleep(1.0 / VISION_FPS)


# # # --------------------
# # # Game objects
# # # --------------------
# # class Food:
# #     def __init__(self, x, y):
# #         self.x = x
# #         self.y = y

# #     def to_shape(self):
# #         """Return an arcade shape for this food (filled circle)"""
# #         cx = self.x * CELL_SIZE + CELL_SIZE // 2
# #         cy = self.y * CELL_SIZE + CELL_SIZE // 2
# #         radius = CELL_SIZE // 2 - 2
# #         # Note: arcade.Ellipse returns a shape that can be added to a ShapeElementList
# #         return arcade.advance_shapes.Ellipse(cx, cy, radius * 2, radius * 2, COLOR_FOOD)


# # class Snake:
# #     def __init__(self, start_x, start_y):
# #         self.body = [(start_x, start_y)]
# #         self.direction = (1, 0)
# #         self.next_direction = (1, 0)
# #         self.grow_pending = 0
# #         self.alive = True

# #     def set_direction(self, dir_tuple):
# #         # Prevent reversing
# #         if (dir_tuple[0] + self.direction[0] == 0 and dir_tuple[1] + self.direction[1] == 0):
# #             return
# #         self.next_direction = dir_tuple

# #     def move(self):
# #         if not self.alive:
# #             return
# #         self.direction = self.next_direction
# #         hx, hy = self.body[0]
# #         new_head = ((hx + self.direction[0]) % GRID_SIZE, (hy + self.direction[1]) % GRID_SIZE)
# #         if new_head in self.body:
# #             self.alive = False
# #             return
# #         self.body.insert(0, new_head)
# #         if self.grow_pending > 0:
# #             self.grow_pending -= 1
# #         else:
# #             self.body.pop()

# #     def grow(self, amount=3):
# #         self.grow_pending += amount

# #     def to_shape_list(self):
# #         """
# #         Build a ShapeElementList representing the snake.
# #         We recreate shapes each draw call (fast enough with ShapeElementList batching).
# #         """
# #         from arcade.shape_list import ShapeElementList
# #         sl = ShapeElementList()

# #         n = len(self.body)
# #         for i, (x, y) in enumerate(self.body):
# #             cx = x * CELL_SIZE + CELL_SIZE // 2
# #             cy = y * CELL_SIZE + CELL_SIZE // 2
# #             half = (CELL_SIZE - 2) / 2.0

# #             if i == 0:
# #                 color = COLOR_SNAKE_HEAD
# #                 # head rectangle (as rounded-ish ellipse for nicer look)
# #                 rect = arcade.advance_shapes.Ellipse(cx, cy, (CELL_SIZE - 2), (CELL_SIZE - 2), color)
# #                 sl.append(rect)
# #                 # eyes as small ellipses
# #                 eye_offset = 6
# #                 sl.append(arcade.advance_shapes.Ellipse(cx - eye_offset, cy + eye_offset, 4, 4, arcade.color.BLACK))
# #                 sl.append(arcade.advance_shapes.Ellipse(cx + eye_offset, cy + eye_offset, 4, 4, arcade.color.BLACK))
# #             else:
# #                 fade = 1.0 - (i / n) * 0.5
# #                 # fade color by scaling RGB channels
# #                 r = int(COLOR_SNAKE_BODY[0] * fade)
# #                 g = int(COLOR_SNAKE_BODY[1] * fade)
# #                 b = int(COLOR_SNAKE_BODY[2] * fade)
# #                 color = (r, g, b)
# #                 rect = arcade.advance_shapes.Rectangle(cx, cy, CELL_SIZE - 2, CELL_SIZE - 2, color)
# #                 sl.append(rect)
# #         return sl


# # # --------------------
# # # Main Game Window
# # # --------------------
# # class SnakeGame(arcade.Window):
# #     def __init__(self):
# #         super().__init__(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE, update_rate=1.0 / GAME_FPS)
# #         arcade.set_background_color(COLOR_BACKGROUND)

# #         # Game state
# #         self.snake = None
# #         self.food = None
# #         self.score = 0
# #         self.high_score = 0
# #         self.game_state = "menu"  # menu / playing / game_over
# #         self.move_counter = 0
# #         self.move_speed = 8  # frames between snake moves (lower = faster)
# #         self.base_move_speed = 8

# #         # Gesture detection
# #         self.gesture_queue = queue.Queue(maxsize=GESTURE_QUEUE_MAX)
# #         self.gesture_detector = GestureDetector(self.gesture_queue, camera_index=0)

# #         # shapes caches used in draw
# #         self.grid_lines = None

# #         # boost (fist) control
# #         self.boost = False

# #         # start
# #         self.setup_menu()

# #     def setup_menu(self):
# #         """Initialize menu state (no camera started)"""
# #         self.snake = None
# #         self.food = None
# #         self.score = 0
# #         self.game_state = "menu"
# #         self.move_counter = 0

# #     def setup_game(self):
# #         """Start or restart a game"""
# #         mid = GRID_SIZE // 2
# #         self.snake = Snake(mid, mid)
# #         self.spawn_food()
# #         self.score = 0
# #         self.game_state = "playing"
# #         self.move_counter = 0
# #         self.move_speed = self.base_move_speed
# #         # start gesture detector
# #         try:
# #             self.gesture_detector.start()
# #         except Exception:
# #             pass

# #     def spawn_food(self):
# #         while True:
# #             x = int(np.random.randint(0, GRID_SIZE))
# #             y = int(np.random.randint(0, GRID_SIZE))
# #             if (x, y) not in self.snake.body:
# #                 self.food = Food(x, y)
# #                 break

# #     def on_close(self):
# #         """Clean-up resources"""
# #         try:
# #             self.gesture_detector.stop()
# #         except Exception:
# #             pass
# #         super().on_close()

# #     def _ensure_grid_lines(self):
# #         """Cache grid line shapes once (they are static)"""
# #         if self.grid_lines is None:
# #             from arcade.advance_shapes.shape_list import ShapeElementList
# #             sl = ShapeElementList()

# #             # verticals
# #             for x in range(0, SCREEN_WIDTH + CELL_SIZE, CELL_SIZE):
# #                 from arcade import shapes
# #                 line = shapes.Line(x, 0, x, SCREEN_HEIGHT, COLOR_GRID, 1)
# #                 sl.append(line)

                
                
                
                
# #                 # sl.append(arcade.create_line(x, 0, x, SCREEN_HEIGHT, COLOR_GRID, 1))
# #             # horizontals
# #             for y in range(0, SCREEN_HEIGHT + CELL_SIZE, CELL_SIZE):
                
                
                
# #                 from arcade import shapes
# #                 line = shapes.Line(y, 0, y, SCREEN_HEIGHT, COLOR_GRID, 1)
# #                 sl.append(line)

# #                 # sl.append(arcade.create_line(0, y, SCREEN_WIDTH, y, COLOR_GRID, 1))
# #             self.grid_lines = sl
# #         return self.grid_lines

# #     def on_draw(self):
# #         self.clear()
# #         if self.game_state == "menu":
# #             self._draw_menu()
# #         elif self.game_state == "playing":
# #             self._draw_play()
# #         elif self.game_state == "game_over":
# #             self._draw_game_over()

# #     def _draw_menu(self):
# #         txt = arcade.Text("GESTURE SNAKE", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 100,
# #                           COLOR_SNAKE_HEAD, font_size=60, anchor_x="center", bold=True)
# #         txt.draw()

# #         sub = arcade.Text("Swipe finger to control snake direction", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20,
# #                           arcade.color.WHITE, font_size=24, anchor_x="center")
# #         sub.draw()

# #         sub2 = arcade.Text("Swipe UP/DOWN/LEFT/RIGHT to start or press SPACE", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 30,
# #                            arcade.color.YELLOW, font_size=20, anchor_x="center")
# #         sub2.draw()

# #         if self.high_score > 0:
# #             hs = arcade.Text(f"High Score: {self.high_score}", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 80,
# #                              arcade.color.GOLD, font_size=28, anchor_x="center", bold=True)
# #             hs.draw()

# #         foot = arcade.Text("Fist to Boost (hold) • Arrow keys fallback", SCREEN_WIDTH // 2, 80,
# #                            arcade.color.GRAY, font_size=14, anchor_x="center")
# #         foot.draw()

# #     def _draw_play(self):
# #         # draw cached grid lines
# #         self._ensure_grid_lines().draw()

# #         # draw food
# #         if self.food:
# #             food_shape = self.food.to_shape()
# #             food_shape.draw()

# #         # draw snake shapes (as ShapeElementList)
# #         if self.snake:
# #             snake_shapes = self.snake.to_shape_list()
# #             snake_shapes.draw()

# #         # score text
# #         score_txt = arcade.Text(f"Score: {self.score}", 20, SCREEN_HEIGHT - 40, arcade.color.WHITE, font_size=24, bold=True)
# #         score_txt.draw()

# #         # boost indicator
# #         boost_txt = arcade.Text(f"Boost: {'ON' if self.boost else 'OFF'}", SCREEN_WIDTH - 220, SCREEN_HEIGHT - 40,
# #                                 arcade.color.YELLOW, font_size=18)
# #         boost_txt.draw()

# #     def _draw_game_over(self):
# #         # faded background overlay via semi-transparent rectangle shape
# #         fade = arcade.advance_shapes.Rectangle(SCREEN_WIDTH//2, SCREEN_HEIGHT//2, SCREEN_WIDTH, SCREEN_HEIGHT,
# #                                               (*COLOR_BACKGROUND, 200))
# #         fade.draw()
# #         # draw last frame elements underneath: grid + snake + food
# #         self._draw_play()

# #         go = arcade.Text("GAME OVER!", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 80,
# #                          arcade.color.RED, font_size=60, anchor_x="center", bold=True)
# #         go.draw()

# #         final = arcade.Text(f"Final Score: {self.score}", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20,
# #                             arcade.color.WHITE, font_size=32, anchor_x="center")
# #         final.draw()

# #         if self.score == self.high_score and self.score > 0:
# #             newhs = arcade.Text("🎉 NEW HIGH SCORE! 🎉", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 30,
# #                                 arcade.color.GOLD, font_size=28, anchor_x="center", bold=True)
# #             newhs.draw()

# #         replay = arcade.Text("Swipe or Press SPACE to play again", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 80,
# #                              arcade.color.YELLOW, font_size=24, anchor_x="center")
# #         replay.draw()

# #     def on_update(self, dt):
# #         # Process gestures if any
# #         processed_gesture = None
# #         while True:
# #             try:
# #                 g = self.gesture_queue.get_nowait()
# #             except queue.Empty:
# #                 break
# #             processed_gesture = g  # keep last in this frame
# #             if g == 'boost_on':
# #                 self.boost = True
# #             elif g == 'boost_off':
# #                 self.boost = False
# #             else:
# #                 # directional gesture
# #                 direction_map = {
# #                     'up': (0, 1),
# #                     'down': (0, -1),
# #                     'left': (-1, 0),
# #                     'right': (1, 0)
# #                 }
# #                 if g in direction_map and self.snake:
# #                     self.snake.set_direction(direction_map[g])
# #         # Start game from menu/game_over if swipe occurred
# #         if self.game_state in ('menu', 'game_over') and processed_gesture in ('up', 'down', 'left', 'right'):
# #             self.setup_game()
# #             return

# #         if self.game_state != "playing":
# #             return

# #         # adjust speed based on boost
# #         current_move_speed = max(2, int(self.move_speed / (2 if self.boost else 1)))

# #         # Move logic controlled by frame counter
# #         self.move_counter += 1
# #         if self.move_counter >= current_move_speed:
# #             self.move_counter = 0
# #             self.snake.move()

# #             # check collision with food
# #             if self.snake.body[0] == (self.food.x, self.food.y):
# #                 self.snake.grow(3)
# #                 self.score += 10
# #                 self.spawn_food()
# #                 # speed up gradually slightly (float -> int)
# #                 if self.move_speed > 3:
# #                     self.move_speed = max(3, self.move_speed - 0.3)

# #             # check alive
# #             if not self.snake.alive:
# #                 # stop gesture thread (we'll restart on new game)
# #                 try:
# #                     self.gesture_detector.stop()
# #                 except Exception:
# #                     pass
# #                 self.game_state = "game_over"
# #                 if self.score > self.high_score:
# #                     self.high_score = self.score

# #     def on_key_press(self, key, modifiers):
# #         # Menu / restart
# #         if self.game_state in ("menu", "game_over"):
# #             if key == arcade.key.SPACE:
# #                 self.setup_game()
# #             return

# #         # Gameplay keys
# #         direction_map = {
# #             arcade.key.UP: (0, 1),
# #             arcade.key.DOWN: (0, -1),
# #             arcade.key.LEFT: (-1, 0),
# #             arcade.key.RIGHT: (1, 0),
# #             arcade.key.W: (0, 1),
# #             arcade.key.S: (0, -1),
# #             arcade.key.A: (-1, 0),
# #             arcade.key.D: (1, 0),
# #         }
# #         if key in direction_map and self.snake:
# #             self.snake.set_direction(direction_map[key])

# #     def on_key_release(self, key, modifiers):
# #         # allow pressing B to toggle boost manually (for testing)
# #         if key == arcade.key.B:
# #             self.boost = not self.boost


# # # --------------------
# # # Main entry
# # # --------------------
# # def main():
# #     print("Starting Gesture-Controlled Snake (Shapes API)")
# #     print(" - Swipe to control direction")
# #     print(" - Fist to boost (hold)")
# #     print(" - Arrow keys / WASD fallback")
# #     window = SnakeGame()
# #     arcade.run()


# # if __name__ == "__main__":
# #     main()




# # # """
# # # High-Performance Gesture-Controlled Snake Game
# # # Install: pip install opencv-python mediapipe arcade numpy
# # # """

# # # import arcade
# # # import cv2
# # # import mediapipe as mp
# # # import numpy as np
# # # from collections import deque
# # # import threading
# # # import queue
# # # import time

# # # # Game Constants
# # # SCREEN_WIDTH = 1200
# # # SCREEN_HEIGHT = 800
# # # GRID_SIZE = 30
# # # CELL_SIZE = 20
# # # SCREEN_TITLE = "Gesture Snake - Swipe to Control!"

# # # # Colors
# # # COLOR_BACKGROUND = arcade.color.DARK_SLATE_GRAY
# # # COLOR_SNAKE_HEAD = arcade.color.LIME_GREEN
# # # COLOR_SNAKE_BODY = arcade.color.GREEN
# # # COLOR_FOOD = arcade.color.RED
# # # COLOR_GRID = (50, 60, 70)

# # # # Performance settings
# # # VISION_FPS = 20
# # # GAME_FPS = 60
# # # CAMERA_WIDTH = 320
# # # CAMERA_HEIGHT = 240


# # # class GestureDetector:
# # #     """Separate thread for gesture detection using MediaPipe"""
    
# # #     def __init__(self, gesture_queue):
# # #         self.gesture_queue = gesture_queue
# # #         self.running = False
# # #         self.thread = None
        
# # #         # MediaPipe setup
# # #         self.mp_hands = mp.solutions.hands
# # #         self.hands = self.mp_hands.Hands(
# # #             static_image_mode=False,
# # #             max_num_hands=1,
# # #             min_detection_confidence=0.6,
# # #             min_tracking_confidence=0.5,
# # #             model_complexity=0  # Fastest model for CPU
# # #         )
        
# # #         # Tracking for swipe detection
# # #         self.position_buffer = deque(maxlen=10)
# # #         self.last_gesture_time = 0
# # #         self.debounce_time = 0.3  # seconds
        
# # #         # Camera
# # #         self.cap = None
        
# # #     def start(self):
# # #         """Start the gesture detection thread"""
# # #         self.running = True
# # #         self.cap = cv2.VideoCapture(1)
# # #         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
# # #         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
# # #         self.cap.set(cv2.CAP_PROP_FPS, VISION_FPS)
        
# # #         self.thread = threading.Thread(target=self._detection_loop, daemon=True)
# # #         self.thread.start()
        
# # #     def stop(self):
# # #         """Stop the gesture detection thread"""
# # #         self.running = False
# # #         if self.thread:
# # #             self.thread.join(timeout=1.0)
# # #         if self.cap:
# # #             self.cap.release()
            
# # #     def _detect_swipe(self, landmarks):
# # #         """Detect swipe gestures from finger movement"""
# # #         # Use index finger tip (landmark 8)
# # #         index_tip = landmarks.landmark[8]
# # #         current_time = time.time()
        
# # #         # Add to buffer
# # #         self.position_buffer.append({
# # #             'x': index_tip.x,
# # #             'y': index_tip.y,
# # #             'time': current_time
# # #         })
        
# # #         # Need at least 5 points to detect swipe
# # #         if len(self.position_buffer) < 5:
# # #             return None
            
# # #         # Check if enough time has passed since last gesture
# # #         if current_time - self.last_gesture_time < self.debounce_time:
# # #             return None
            
# # #         # Calculate movement vector
# # #         start_pos = self.position_buffer[0]
# # #         end_pos = self.position_buffer[-1]
        
# # #         dx = end_pos['x'] - start_pos['x']
# # #         dy = end_pos['y'] - start_pos['y']
# # #         dt = end_pos['time'] - start_pos['time']
        
# # #         if dt == 0:
# # #             return None
            
# # #         # Calculate velocity
# # #         vx = dx / dt
# # #         vy = dy / dt
# # #         speed = np.sqrt(vx**2 + vy**2)
        
# # #         # Threshold for swipe detection
# # #         if speed < 1.5:
# # #             return None
            
# # #         # Determine direction (horizontal or vertical dominant)
# # #         if abs(dx) > abs(dy):
# # #             # Horizontal swipe
# # #             if dx > 0:
# # #                 gesture = 'right'
# # #             else:
# # #                 gesture = 'left'
# # #         else:
# # #             # Vertical swipe
# # #             if dy > 0:
# # #                 gesture = 'down'
# # #             else:
# # #                 gesture = 'up'
                
# # #         self.last_gesture_time = current_time
# # #         self.position_buffer.clear()
# # #         return gesture
        
# # #     def _detection_loop(self):
# # #         """Main detection loop running in separate thread"""
# # #         while self.running:
# # #             ret, frame = self.cap.read()
# # #             if not ret:
# # #                 continue
                
# # #             # Flip frame horizontally for mirror effect
# # #             frame = cv2.flip(frame, 1)
            
# # #             # Convert to RGB for MediaPipe
# # #             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
# # #             # Process with MediaPipe
# # #             results = self.hands.process(rgb_frame)
            
# # #             if results.multi_hand_landmarks:
# # #                 for hand_landmarks in results.multi_hand_landmarks:
# # #                     gesture = self._detect_swipe(hand_landmarks)
                    
# # #                     if gesture:
# # #                         # Send gesture to game (non-blocking)
# # #                         try:
# # #                             self.gesture_queue.put_nowait(gesture)
# # #                             print(f"Gesture detected: {gesture}")
# # #                         except queue.Full:
# # #                             pass
                            
# # #             # Small delay to control FPS
# # #             time.sleep(1.0 / VISION_FPS)

# # # class Food:
# # #     """Simple food object"""

# # #     def __init__(self, x, y):
# # #         self.x = x
# # #         self.y = y

# # #     def draw(self):
# # #         # Convert to pixel center
# # #         center_x = self.x * CELL_SIZE + CELL_SIZE // 2
# # #         center_y = self.y * CELL_SIZE + CELL_SIZE // 2

# # #         # Draw food (circle or square)
# # #         arcade.draw_circle_filled(
# # #             center_x,
# # #             center_y,
# # #             CELL_SIZE // 2 - 2,
# # #             COLOR_FOOD
# # #         )






# # # class Snake:
# # #     """Snake with smooth movement"""
    
# # #     def __init__(self, start_x, start_y):
# # #         self.body = [(start_x, start_y)]
# # #         self.direction = (1, 0)  # Start moving right
# # #         self.next_direction = (1, 0)
# # #         self.grow_pending = 0
# # #         self.alive = True
        
# # #     def set_direction(self, direction):
# # #         """Set new direction (with opposite direction check)"""
# # #         if (direction[0] + self.direction[0] == 0 and 
# # #             direction[1] + self.direction[1] == 0):
# # #             return
# # #         self.next_direction = direction
        
# # #     def move(self):
# # #         """Move the snake"""
# # #         if not self.alive:
# # #             return
            
# # #         self.direction = self.next_direction
# # #         head_x, head_y = self.body[0]
# # #         new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
# # #         # Wrap around edges
# # #         new_head = (new_head[0] % GRID_SIZE, new_head[1] % GRID_SIZE)
        
# # #         # Check self collision
# # #         if new_head in self.body:
# # #             self.alive = False
# # #             return
            
# # #         self.body.insert(0, new_head)
        
# # #         # Handle growth
# # #         if self.grow_pending > 0:
# # #             self.grow_pending -= 1
# # #         else:
# # #             self.body.pop()
            
# # #     def grow(self, amount=3):
# # #         """Grow the snake"""
# # #         self.grow_pending += amount
        
# # #     def draw(self):
# # #         """Draw the snake with gradient effect"""
# # #         for i, (x, y) in enumerate(self.body):

# # #             # Convert grid to pixel center
# # #             center_x = x * CELL_SIZE + CELL_SIZE // 2
# # #             center_y = y * CELL_SIZE + CELL_SIZE // 2

# # #             # Gradient from head to tail
# # #             if i == 0:
# # #                 color = COLOR_SNAKE_HEAD

# # #                 # Eyes on head
# # #                 eye_offset = 6
# # #                 arcade.draw_circle_filled(
# # #                     center_x - eye_offset,
# # #                     center_y + eye_offset,
# # #                     2,
# # #                     arcade.color.BLACK
# # #                 )
# # #                 arcade.draw_circle_filled(
# # #                     center_x + eye_offset,
# # #                     center_y + eye_offset,
# # #                     2,
# # #                     arcade.color.BLACK
# # #                 )
# # #             else:
# # #                 fade = 1.0 - (i / len(self.body)) * 0.5
# # #                 color = tuple(int(c * fade) for c in COLOR_SNAKE_BODY)

# # #             # DRAW USING SAFE ARCADE 3.X METHOD
# # #             arcade.draw.lrtb_rectangle_filled(
# # #                 center_x=center_x,
# # #                 center_y=center_y,
# # #                 width=CELL_SIZE - 2,
# # #                 height=CELL_SIZE - 2,
# # #                 color=color
# # #             )





















        
# # # def draw(self):
# # #     """Draw the snake with gradient effect"""
# # #     for i, (x, y) in enumerate(self.body):

# # #         # Convert grid cell to pixel center
# # #         center_x = x * CELL_SIZE + CELL_SIZE // 2
# # #         center_y = y * CELL_SIZE + CELL_SIZE // 2

# # #         # Gradient from head to tail
# # #         if i == 0:
# # #             color = COLOR_SNAKE_HEAD

# # #             # Eyes
# # #             eye_offset = 6
# # #             arcade.draw_circle_filled(
# # #                 center_x - eye_offset,
# # #                 center_y + eye_offset,
# # #                 2,
# # #                 arcade.color.BLACK
# # #             )
# # #             arcade.draw_circle_filled(
# # #                 center_x + eye_offset,
# # #                 center_y + eye_offset,
# # #                 2,
# # #                 arcade.color.BLACK
# # #             )
# # #         else:
# # #             fade = 1.0 - (i / len(self.body)) * 0.5
# # #             color = tuple(int(c * fade) for c in COLOR_SNAKE_BODY)

# # #         # Draw body segment — SAFE for Arcade 3.x
# # #         arcade.draw.lrtb_rectangle_filled(
# # #             center_x=center_x,
# # #             center_y=center_y,
# # #             width=CELL_SIZE - 2,
# # #             height=CELL_SIZE - 2,
# # #             color=color
# # #         )






# # # class SnakeGame(arcade.Window):
# # #     """Main game window with gesture control"""
    
# # #     def __init__(self):
# # #         super().__init__(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE, update_rate=1/GAME_FPS)
# # #         arcade.set_background_color(COLOR_BACKGROUND)
        
# # #         # Game state
# # #         self.snake = None
# # #         self.food = None
# # #         self.score = 0
# # #         self.high_score = 0
# # #         self.game_state = "menu"  # menu, playing, game_over
# # #         self.move_counter = 0
# # #         self.move_speed = 8  # Frames between moves (lower = faster)
        
# # #         # Gesture detection
# # #         self.gesture_queue = queue.Queue(maxsize=5)
# # #         self.gesture_detector = GestureDetector(self.gesture_queue)
        
# # #         # UI elements
# # #         self.ui_batch = None
        
# # #     def setup(self):
# # #         """Set up the game"""
# # #         self.snake = Snake(GRID_SIZE // 2, GRID_SIZE // 2)
# # #         self.spawn_food()
# # #         self.score = 0
# # #         self.game_state = "playing"
# # #         self.move_counter = 0
        
# # #         # Start gesture detection
# # #         self.gesture_detector.start()
        
# # #     def spawn_food(self):
# # #         """Spawn food at random location (not on snake)"""
# # #         while True:
# # #             x = np.random.randint(0, GRID_SIZE)
# # #             y = np.random.randint(0, GRID_SIZE)
# # #             if (x, y) not in self.snake.body:
# # #                 self.food = Food(x, y)
# # #                 break
                
# # #     def on_draw(self):
# # #         """Render the game"""
# # #         self.clear()
        
# # #         if self.game_state == "menu":
# # #             self.draw_menu()
# # #         elif self.game_state == "playing":
# # #             self.draw_game()
# # #         elif self.game_state == "game_over":
# # #             self.draw_game_over()
            
# # #     def draw_menu(self):
# # #         """Draw start menu"""
# # #         arcade.draw_text(
# # #             "GESTURE SNAKE",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 + 100,
# # #             arcade.color.LIME_GREEN,
# # #             font_size=60,
# # #             anchor_x="center",
# # #             bold=True
# # #         )
        
# # #         arcade.draw_text(
# # #             "Swipe finger to control snake direction",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 + 20,
# # #             arcade.color.WHITE,
# # #             font_size=24,
# # #             anchor_x="center"
# # #         )
        
# # #         arcade.draw_text(
# # #             "Swipe UP/DOWN/LEFT/RIGHT to start",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 - 30,
# # #             arcade.color.YELLOW,
# # #             font_size=20,
# # #             anchor_x="center"
# # #         )
        
# # #         if self.high_score > 0:
# # #             arcade.draw_text(
# # #                 f"High Score: {self.high_score}",
# # #                 SCREEN_WIDTH // 2,
# # #                 SCREEN_HEIGHT // 2 - 80,
# # #                 arcade.color.GOLD,
# # #                 font_size=28,
# # #                 anchor_x="center",
# # #                 bold=True
# # #             )
            
# # #         arcade.draw_text(
# # #             "Or press SPACE / Arrow Keys",
# # #             SCREEN_WIDTH // 2,
# # #             100,
# # #             arcade.color.GRAY,
# # #             font_size=16,
# # #             anchor_x="center"
# # #         )
        
# # #     def draw_game(self):
# # #         """Draw game elements"""
# # #         # Draw grid
# # #         for x in range(0, SCREEN_WIDTH, CELL_SIZE):
# # #             arcade.draw_line(x, 0, x, SCREEN_HEIGHT, COLOR_GRID, 1)
# # #         for y in range(0, SCREEN_HEIGHT, CELL_SIZE):
# # #             arcade.draw_line(0, y, SCREEN_WIDTH, y, COLOR_GRID, 1)
            
# # #         # Draw food
# # #         if self.food:
# # #             self.food.draw()
            
# # #         # Draw snake
# # #         if self.snake:
# # #             self.snake.draw()
            
# # #         # Draw score
# # #         arcade.draw_text(
# # #             f"Score: {self.score}",
# # #             20,
# # #             SCREEN_HEIGHT - 40,
# # #             arcade.color.WHITE,
# # #             font_size=24,
# # #             bold=True
# # #         )
        
# # #         # Draw gesture indicator
# # #         arcade.draw_text(
# # #             "👆 Swipe to control",
# # #             SCREEN_WIDTH - 200,
# # #             SCREEN_HEIGHT - 40,
# # #             arcade.color.YELLOW,
# # #             font_size=18
# # #         )
        
# # #     def draw_game_over(self):
# # #         """Draw game over screen"""
# # #         # Draw faded game
# # #         self.draw_game()
        
# # #         # Overlay
# # #         arcade.draw_lrbt_rectangle_filled(
# # #             0, SCREEN_WIDTH, SCREEN_HEIGHT, 0,
# # #             (*COLOR_BACKGROUND, 200)
# # #         )
        
# # #         arcade.draw_text(
# # #             "GAME OVER!",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 + 80,
# # #             arcade.color.RED,
# # #             font_size=60,
# # #             anchor_x="center",
# # #             bold=True
# # #         )
        
# # #         arcade.draw_text(
# # #             f"Final Score: {self.score}",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 + 20,
# # #             arcade.color.WHITE,
# # #             font_size=32,
# # #             anchor_x="center"
# # #         )
        
# # #         if self.score == self.high_score and self.score > 0:
# # #             arcade.draw_text(
# # #                 "🎉 NEW HIGH SCORE! 🎉",
# # #                 SCREEN_WIDTH // 2,
# # #                 SCREEN_HEIGHT // 2 - 30,
# # #                 arcade.color.GOLD,
# # #                 font_size=28,
# # #                 anchor_x="center",
# # #                 bold=True
# # #             )
            
# # #         arcade.draw_text(
# # #             "Swipe or Press SPACE to play again",
# # #             SCREEN_WIDTH // 2,
# # #             SCREEN_HEIGHT // 2 - 80,
# # #             arcade.color.YELLOW,
# # #             font_size=24,
# # #             anchor_x="center"
# # #         )
        
# # #     def on_update(self, delta_time):
# # #         """Update game logic"""
# # #         if self.game_state != "playing":
# # #             # Check for gesture to start/restart
# # #             try:
# # #                 gesture = self.gesture_queue.get_nowait()
# # #                 if self.game_state == "menu":
# # #                     self.setup()
# # #                 elif self.game_state == "game_over":
# # #                     self.setup()
# # #             except queue.Empty:
# # #                 pass
# # #             return
            
# # #         # Process gestures
# # #         try:
# # #             gesture = self.gesture_queue.get_nowait()
# # #             direction_map = {
# # #                 'up': (0, 1),
# # #                 'down': (0, -1),
# # #                 'left': (-1, 0),
# # #                 'right': (1, 0)
# # #             }
# # #             if gesture in direction_map:
# # #                 self.snake.set_direction(direction_map[gesture])
# # #         except queue.Empty:
# # #             pass
            
# # #         # Move snake at controlled speed
# # #         self.move_counter += 1
# # #         if self.move_counter >= self.move_speed:
# # #             self.move_counter = 0
# # #             self.snake.move()
            
# # #             # Check if snake is alive
# # #             if not self.snake.alive:
# # #                 self.game_state = "game_over"
# # #                 if self.score > self.high_score:
# # #                     self.high_score = self.score
# # #                 return
                
# # #             # Check food collision
# # #             if self.snake.body[0] == (self.food.x, self.food.y):
# # #                 self.snake.grow(3)
# # #                 self.score += 10
# # #                 self.spawn_food()
                
# # #                 # Speed up slightly
# # #                 if self.move_speed > 3:
# # #                     self.move_speed -= 0.1
                    
# # #     def on_key_press(self, key, modifiers):
# # #         """Handle keyboard input (fallback controls)"""
# # #         if self.game_state == "menu" or self.game_state == "game_over":
# # #             if key == arcade.key.SPACE:
# # #                 self.setup()
# # #             return
            
# # #         if self.game_state == "playing":
# # #             direction_map = {
# # #                 arcade.key.UP: (0, 1),
# # #                 arcade.key.DOWN: (0, -1),
# # #                 arcade.key.LEFT: (-1, 0),
# # #                 arcade.key.RIGHT: (1, 0),
# # #                 arcade.key.W: (0, 1),
# # #                 arcade.key.S: (0, -1),
# # #                 arcade.key.A: (-1, 0),
# # #                 arcade.key.D: (1, 0),
# # #             }
# # #             if key in direction_map:
# # #                 self.snake.set_direction(direction_map[key])
                
# # #     def on_close(self):
# # #         """Clean up on window close"""
# # #         self.gesture_detector.stop()
# # #         super().on_close()


# # # def main():
# # #     """Main entry point"""
# # #     print("Starting Gesture-Controlled Snake Game...")
# # #     print("Controls:")
# # #     print("- Swipe finger in camera to control snake")
# # #     print("- Fallback: Arrow keys or WASD")
# # #     print("\nMake sure your camera is connected!")
    
# # #     game = SnakeGame()
# # #     game.setup()
# # #     arcade.run()


# # # if __name__ == "__main__":
# # #     main()