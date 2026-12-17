"""
🎨 FUTURISTIC AI GESTURE WHITEBOARD
A next-generation hand-tracking drawing application with AI shape recognition,
neon effects, gesture controls, and advanced features.

Controls:
- Index finger only = Draw
- Index + Middle finger = Move cursor (no drawing)
- Open palm = Clear canvas
- Hover color box 1s = Select color
- M = Toggle mirror mode
- +/- = Increase/Decrease brush size
- 1-3 = Camera+Canvas themes | 4-8 = Canvas-only themes (Paint mode)
- S = Save canvas
- L = Load last saved
- R = Replay drawing
- A = Toggle AI shape beautifier
- Q = Quit

Created with: OpenCV, Mediapipe, NumPy
"""

import cv2
import numpy as np
import mediapipe as mp
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Application configuration"""
    # Camera settings
    cam_width: int = 1280
    cam_height: int = 720
    
    # Drawing settings
    min_brush_size: int = 2
    max_brush_size: int = 25
    glow_iterations: int = 2
    glow_kernel_size: int = 9
    
    # Gesture thresholds
    pinch_threshold: int = 40  # pixels
    fist_threshold: float = 0.6  # ratio of curled fingers
    hover_duration: float = 1.0  # seconds for color selection
    
    # Hand tracking
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.7
    
    # UI settings
    color_box_size: int = 80
    color_box_padding: int = 20
    ui_alpha: float = 0.85
    
    # Performance
    max_history: int = 10000  # maximum stroke points
    fps_avg_frames: int = 30
    
    
    # Theme colors
    themes = {
        'light': {'bg': (240, 240, 240), 'text': (50, 50, 50), 'ui': (200, 200, 200), 'name': 'Light Gray', 'canvas_only': False},
        'dark': {'bg': (30, 30, 30), 'text': (220, 220, 220), 'ui': (60, 60, 60), 'name': 'Dark', 'canvas_only': False},
        'grid': {'bg': (45, 45, 45), 'text': (200, 200, 200), 'ui': (70, 70, 70), 'name': 'Grid', 'canvas_only': False},
        'whiteboard': {'bg': (255, 255, 255), 'text': (0, 0, 0), 'ui': (230, 230, 230), 'name': 'Whiteboard', 'canvas_only': True},
        'blackboard': {'bg': (20, 25, 20), 'text': (200, 255, 200), 'ui': (40, 50, 40), 'name': 'Blackboard', 'canvas_only': True},
        'blue': {'bg': (60, 40, 20), 'text': (255, 255, 255), 'ui': (100, 80, 60), 'name': 'Blue Paper', 'canvas_only': True},
        'vintage': {'bg': (220, 210, 190), 'text': (80, 60, 40), 'ui': (200, 190, 170), 'name': 'Vintage', 'canvas_only': True},
        'neon': {'bg': (10, 10, 30), 'text': (255, 0, 255), 'ui': (30, 30, 60), 'name': 'Neon Night', 'canvas_only': True}
    }

# ============================================================================
# UTILITY CLASSES
# ============================================================================

class StrokeRecorder:
    """Records and replays drawing strokes"""
    
    def __init__(self, max_points: int = 10000):
        self.strokes: List[List[Tuple]] = []
        self.current_stroke: List[Tuple] = []
        self.max_points = max_points
        self.total_distance = 0.0
        self.start_time = time.time()
        
    def add_point(self, point: Tuple[int, int], color: Tuple, size: int):
        """Add a point to current stroke"""
        timestamp = time.time()
        self.current_stroke.append((point, color, size, timestamp))
        
        # Calculate distance
        if len(self.current_stroke) > 1:
            prev_point = self.current_stroke[-2][0]
            dist = math.hypot(point[0] - prev_point[0], point[1] - prev_point[1])
            self.total_distance += dist
    
    def finish_stroke(self):
        """End current stroke and start new one"""
        if self.current_stroke:
            self.strokes.append(self.current_stroke[:])
            self.current_stroke = []
            
            # Limit total points
            total_points = sum(len(s) for s in self.strokes)
            while total_points > self.max_points and self.strokes:
                total_points -= len(self.strokes[0])
                self.strokes.pop(0)
    
    def clear(self):
        """Clear all strokes"""
        self.strokes = []
        self.current_stroke = []
        self.total_distance = 0.0
        self.start_time = time.time()
    
    def get_average_speed(self) -> float:
        """Calculate average drawing speed in pixels/second"""
        elapsed = time.time() - self.start_time
        return self.total_distance / max(elapsed, 0.1)
    
    def replay(self, canvas: np.ndarray, speed_multiplier: float = 2.0):
        """Generator for replaying strokes"""
        for stroke in self.strokes:
            for i, (point, color, size, _) in enumerate(stroke):
                if i > 0:
                    prev_point = stroke[i-1][0]
                    cv2.line(canvas, prev_point, point, color, size, cv2.LINE_AA)
                yield canvas.copy()

class ShapeDetector:
    """AI-powered shape detection and beautification"""
    
    def __init__(self):
        self.min_points = 8  # Reduced for better detection
    
    def detect_and_beautify(self, points: List[Tuple[int, int]]) -> Optional[Tuple[str, np.ndarray]]:
        """Detect shape and return beautified version"""
        if len(points) < self.min_points:
            return None
        
        points_array = np.array(points, dtype=np.int32)
        
        # Check if closed shape
        start_end_dist = math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1])
        is_closed = start_end_dist < 50
        
        if not is_closed:
            # Try to detect arrows or lines
            arrow_result = self._detect_arrow(points_array)
            if arrow_result:
                return arrow_result
            return self._beautify_line(points_array)
        
        return self._beautify_closed_shape(points_array)
    
    def _beautify_line(self, points: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
        """Straighten lines"""
        if len(points) < 3:
            return None
        
        start = points[0]
        end = points[-1]
        line_length = np.linalg.norm(end - start)
        
        if line_length < 30:
            return None
        
        # Check straightness
        deviations = []
        for point in points[1:-1]:
            d = abs(np.cross(end - start, start - point)) / line_length
            deviations.append(d)
        
        avg_deviation = np.mean(deviations) if deviations else 0
        
        if avg_deviation < 30:  # Increased tolerance
            return "Line", np.array([start, end])
        
        return None
    
    def _detect_arrow(self, points: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
        """Detect arrow shapes"""
        if len(points) < 10:
            return None
        
        # Simple arrow detection: check if there's a pointed end
        start = points[0]
        end = points[-1]
        middle_idx = len(points) // 2
        middle = points[middle_idx]
        
        # Check for sharp point at the end
        if len(points) > 15:
            last_10 = points[-10:]
            # If points converge to a point, it might be an arrow
            end_spread = np.std([p[0] for p in last_10]) + np.std([p[1] for p in last_10])
            
            if end_spread < 20:
                # Draw simple arrow
                line_start = points[0]
                line_end = points[-1]
                arrow_pts = self._create_arrow(line_start, line_end)
                return "Arrow", arrow_pts
        
        return None
    
    def _create_arrow(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Create perfect arrow"""
        # Main line
        arrow_points = [start, end]
        
        # Arrow head
        angle = np.arctan2(end[1] - start[1], end[0] - start[0])
        arrow_length = 20
        arrow_angle = np.pi / 6  # 30 degrees
        
        # Left wing
        left_x = int(end[0] - arrow_length * np.cos(angle - arrow_angle))
        left_y = int(end[1] - arrow_length * np.sin(angle - arrow_angle))
        
        # Right wing
        right_x = int(end[0] - arrow_length * np.cos(angle + arrow_angle))
        right_y = int(end[1] - arrow_length * np.sin(angle + arrow_angle))
        
        # Create arrow path
        arrow_pts = np.array([
            start,
            end,
            [left_x, left_y],
            end,
            [right_x, right_y]
        ])
        
        return arrow_pts
    
    def _beautify_closed_shape(self, points: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
        """Detect and beautify circles, ellipses, rectangles, triangles, pentagons, hexagons, stars"""
        # Calculate shape properties
        center = np.mean(points, axis=0).astype(int)
        distances = [np.linalg.norm(p - center) for p in points]
        mean_radius = np.mean(distances)
        radius_variance = np.var(distances)
        
        # Circle detection (tighter tolerance)
        if radius_variance < (mean_radius * 0.15) ** 2 and mean_radius > 15:
            return self._perfect_circle(center, mean_radius)
        
        # Ellipse detection
        if radius_variance < (mean_radius * 0.35) ** 2 and mean_radius > 20:
            ellipse_result = self._detect_ellipse(points)
            if ellipse_result:
                return ellipse_result
        
        # Polygon detection with better approximation
        epsilon = 0.03 * cv2.arcLength(points, True)  # Increased from 0.02
        approx = cv2.approxPolyDP(points, epsilon, True)
        num_sides = len(approx)
        
        # Triangle
        if num_sides == 3:
            return self._perfect_triangle(approx)
        
        # Rectangle/Square
        elif num_sides == 4:
            return self._perfect_rectangle(approx)
        
        # Pentagon
        elif num_sides == 5:
            return self._perfect_polygon(center, mean_radius, 5, "Pentagon")
        
        # Hexagon
        elif num_sides == 6:
            return self._perfect_polygon(center, mean_radius, 6, "Hexagon")
        
        # Heptagon/Octagon
        elif num_sides == 7:
            return self._perfect_polygon(center, mean_radius, 7, "Heptagon")
        elif num_sides == 8:
            return self._perfect_polygon(center, mean_radius, 8, "Octagon")
        
        # Star detection (10-12 points with high variance)
        elif num_sides >= 9 and num_sides <= 12:
            if radius_variance > (mean_radius * 0.2) ** 2:
                star_result = self._detect_star(points, center, mean_radius)
                if star_result:
                    return star_result
        
        # Default to circle for many-sided polygons
        elif num_sides > 8:
            if radius_variance < (mean_radius * 0.25) ** 2:
                return self._perfect_circle(center, mean_radius)
        
        return None
    
    def _perfect_circle(self, center: np.ndarray, radius: float) -> Tuple[str, np.ndarray]:
        """Generate perfect circle"""
        points = []
        num_points = max(50, int(radius * 2))
        for angle in np.linspace(0, 2 * np.pi, num_points):
            x = int(center[0] + radius * np.cos(angle))
            y = int(center[1] + radius * np.sin(angle))
            points.append([x, y])
        return "Circle", np.array(points, dtype=np.int32)
    
    def _detect_ellipse(self, points: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
        """Detect and create perfect ellipse"""
        if len(points) < 5:
            return None
        
        try:
            # Fit ellipse using OpenCV
            ellipse = cv2.fitEllipse(points)
            center, axes, angle = ellipse
            
            # Generate ellipse points
            ellipse_points = []
            num_points = 100
            a, b = int(axes[0] / 2), int(axes[1] / 2)
            
            # Don't detect as ellipse if it's too circular
            aspect_ratio = max(a, b) / max(min(a, b), 1)
            if aspect_ratio < 1.3:  # Too circular
                return None
            
            for t in np.linspace(0, 2 * np.pi, num_points):
                x = int(center[0] + a * np.cos(t) * np.cos(np.radians(angle)) - 
                        b * np.sin(t) * np.sin(np.radians(angle)))
                y = int(center[1] + a * np.cos(t) * np.sin(np.radians(angle)) + 
                        b * np.sin(t) * np.cos(np.radians(angle)))
                ellipse_points.append([x, y])
            
            return "Ellipse", np.array(ellipse_points, dtype=np.int32)
        except:
            return None
    
    def _perfect_triangle(self, approx: np.ndarray) -> Tuple[str, np.ndarray]:
        """Generate perfect triangle"""
        points = approx.reshape(-1, 2)
        return "Triangle", np.vstack([points, points[0:1]])
    
    def _perfect_rectangle(self, approx: np.ndarray) -> Tuple[str, np.ndarray]:
        """Generate perfect rectangle"""
        points = approx.reshape(-1, 2)
        x_coords = points[:, 0]
        y_coords = points[:, 1]
        
        min_x, max_x = np.min(x_coords), np.max(x_coords)
        min_y, max_y = np.min(y_coords), np.max(y_coords)
        
        # Check if it's a square
        width = max_x - min_x
        height = max_y - min_y
        aspect_ratio = max(width, height) / max(min(width, height), 1)
        
        if aspect_ratio < 1.2:  # Nearly square
            # Make it a perfect square
            side = (width + height) // 2
            center_x = (min_x + max_x) // 2
            center_y = (min_y + max_y) // 2
            half_side = side // 2
            
            perfect_square = np.array([
                [center_x - half_side, center_y - half_side],
                [center_x + half_side, center_y - half_side],
                [center_x + half_side, center_y + half_side],
                [center_x - half_side, center_y + half_side],
                [center_x - half_side, center_y - half_side]
            ])
            return "Square", perfect_square
        
        perfect_rect = np.array([
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y],
            [min_x, min_y]
        ])
        return "Rectangle", perfect_rect
    
    def _perfect_polygon(self, center: np.ndarray, radius: float, sides: int, name: str) -> Tuple[str, np.ndarray]:
        """Generate perfect regular polygon"""
        points = []
        for i in range(sides + 1):  # +1 to close the shape
            angle = 2 * np.pi * i / sides - np.pi / 2  # Start from top
            x = int(center[0] + radius * np.cos(angle))
            y = int(center[1] + radius * np.sin(angle))
            points.append([x, y])
        return name, np.array(points, dtype=np.int32)
    
    def _detect_star(self, points: np.ndarray, center: np.ndarray, mean_radius: float) -> Optional[Tuple[str, np.ndarray]]:
        """Detect and create perfect star (5-pointed)"""
        # Create 5-pointed star
        star_points = []
        outer_radius = mean_radius
        inner_radius = mean_radius * 0.4
        
        for i in range(10):  # 5 outer points + 5 inner points
            angle = 2 * np.pi * i / 10 - np.pi / 2
            if i % 2 == 0:  # Outer point
                radius = outer_radius
            else:  # Inner point
                radius = inner_radius
            
            x = int(center[0] + radius * np.cos(angle))
            y = int(center[1] + radius * np.sin(angle))
            star_points.append([x, y])
        
        star_points.append(star_points[0])  # Close the shape
        return "Star", np.array(star_points, dtype=np.int32)

class FPSCounter:
    """Smooth FPS calculation"""
    
    def __init__(self, avg_frames: int = 30):
        self.frame_times = deque(maxlen=avg_frames)
        self.prev_time = time.time()
    
    def update(self) -> float:
        """Update and return current FPS"""
        curr_time = time.time()
        delta = curr_time - self.prev_time
        self.prev_time = curr_time
        
        if delta > 0:
            self.frame_times.append(1.0 / delta)
        
        return np.mean(self.frame_times) if self.frame_times else 0.0

# ============================================================================
# MAIN APPLICATION
# ============================================================================

class FuturisticWhiteboard:
    """Main application class"""
    
    def __init__(self):
        self.config = Config()
        
        # Initialize Mediapipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(3, self.config.cam_width)
        self.cap.set(4, self.config.cam_height)
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        # Canvas setup
        self.canvas = np.zeros((self.config.cam_height, self.config.cam_width, 3), np.uint8)
        
        # Drawing state
        self.drawing_color = (0, 255, 255)  # Yellow
        self.brush_size = 10
        self.prev_point = None
        self.is_drawing = False
        
        # Color palette
        self.colors = [
            ("Red", (0, 0, 255)),
            ("Green", (0, 255, 0)),
            ("Blue", (255, 0, 0)),
            ("Yellow", (0, 255, 255)),
            ("Eraser", (255, 255, 255))
        ]
        self.selected_color_index = 3  # Yellow
        self.hover_start_time = None
        self.hover_color_index = None
        
        # Features
        self.recorder = StrokeRecorder(self.config.max_history)
        self.shape_detector = ShapeDetector()
        self.fps_counter = FPSCounter(self.config.fps_avg_frames)
        
        # Modes
        self.ai_mode = True
        self.mirror_mode = False
        self.theme = 'dark'
        self.theme_list = list(self.config.themes.keys())
        self.replaying = False
        
        # UI
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.last_detected_shape = ""
        self.shape_display_time = 0
        
        # File management
        self.save_file = "whiteboard_save.png"
        
        print(">>> Futuristic AI Gesture Whiteboard Initialized!")
        print(">>> Controls: 1 Finger=Draw | 2 Fingers=Cursor | Palm=Clear")
        print("            M=Mirror | A=AI Toggle | +/-=Brush | 1-8=Themes")
        print("            S=Save | L=Load | R=Replay | Q=Quit")
        print(">>> Themes: 1-3=Camera+Canvas | 4-8=Canvas Only (Paint mode)")
        print(">>> AI Shape Detection: ON (Press 'A' to toggle)")
    
    def calculate_brush_size(self, distance: float) -> int:
        """Calculate brush size based on pinch distance"""
        # Map distance to brush size (closer = thinner)
        min_dist = 20
        max_dist = 60
        
        normalized = (distance - min_dist) / (max_dist - min_dist)
        normalized = max(0, min(1, normalized))
        
        size = int(self.config.min_brush_size + 
                   normalized * (self.config.max_brush_size - self.config.min_brush_size))
        return size
    
    def detect_gesture(self, hand_landmarks, w: int, h: int) -> Tuple[str, Optional[Tuple]]:
        """Detect hand gesture and return type and fingertip position"""
        landmarks = hand_landmarks.landmark
        
        # Get fingertip positions
        index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = landmarks[self.mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = landmarks[self.mp_hands.HandLandmark.PINKY_TIP]
        
        index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
        
        # Get knuckle positions for finger extension detection
        index_mcp = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_MCP]
        middle_mcp = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        ring_mcp = landmarks[self.mp_hands.HandLandmark.RING_FINGER_MCP]
        pinky_mcp = landmarks[self.mp_hands.HandLandmark.PINKY_MCP]
        
        # Check which fingers are extended (tip above knuckle in y-coordinate)
        index_extended = index_tip.y < index_mcp.y
        middle_extended = middle_tip.y < middle_mcp.y
        ring_extended = ring_tip.y < ring_mcp.y
        pinky_extended = pinky_tip.y < pinky_mcp.y
        
        # Open palm detection (all fingers extended)
        if index_extended and middle_extended and ring_extended and pinky_extended:
            return "palm", None
        
        # Index + Middle finger = Move cursor without drawing
        if index_extended and middle_extended and not ring_extended and not pinky_extended:
            return "pointer", (index_x, index_y)
        
        # Only Index finger = Draw
        if index_extended and not middle_extended and not ring_extended and not pinky_extended:
            return "draw", (index_x, index_y)
        
        # Default: no gesture
        return "none", None
    
    def apply_glow_effect(self, canvas: np.ndarray, color: Tuple, size: int) -> np.ndarray:
        """Apply neon glow effect to recent strokes"""
        if size < 3:
            return canvas
        
        # Create glow layer
        glow = canvas.copy()
        kernel_size = min(self.config.glow_kernel_size, size * 3)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        glow = cv2.GaussianBlur(glow, (kernel_size, kernel_size), 0)
        
        # Blend
        canvas = cv2.addWeighted(canvas, 0.7, glow, 0.3, 0)
        return canvas
    
    def draw_grid_background(self, img: np.ndarray):
        """Draw grid pattern on background"""
        h, w = img.shape[:2]
        grid_color = (60, 60, 60)
        grid_spacing = 50
        
        for x in range(0, w, grid_spacing):
            cv2.line(img, (x, 0), (x, h), grid_color, 1)
        for y in range(0, h, grid_spacing):
            cv2.line(img, (0, y), (w, y), grid_color, 1)
    
    def apply_theme_background(self, canvas_with_drawing: np.ndarray) -> np.ndarray:
        """Apply current theme background to canvas"""
        theme_config = self.config.themes[self.theme]
        bg_color = theme_config['bg']
        
        # Create background
        themed_canvas = np.full_like(canvas_with_drawing, bg_color)
        
        # Add grid if grid theme
        if self.theme == 'grid':
            self.draw_grid_background(themed_canvas)
        
        # Add subtle texture for whiteboard/blackboard
        if self.theme == 'whiteboard':
            noise = np.random.randint(-5, 5, themed_canvas.shape, dtype=np.int16)
            themed_canvas = np.clip(themed_canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif self.theme == 'blackboard':
            # Blackboard texture with slight green tint variations
            noise = np.random.randint(-3, 3, themed_canvas.shape, dtype=np.int16)
            themed_canvas = np.clip(themed_canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif self.theme == 'vintage':
            # Add paper texture
            noise = np.random.randint(-8, 8, themed_canvas.shape, dtype=np.int16)
            themed_canvas = np.clip(themed_canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Blend canvas drawings onto background
        mask = cv2.cvtColor(canvas_with_drawing, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        themed_canvas = cv2.bitwise_and(themed_canvas, themed_canvas, mask=cv2.bitwise_not(mask))
        themed_canvas = cv2.add(themed_canvas, canvas_with_drawing)
        
        return themed_canvas
    
    def draw_color_palette(self, frame: np.ndarray):
        """Draw floating color palette"""
        box_size = self.config.color_box_size
        padding = self.config.color_box_padding
        y_pos = padding
        
        for i, (name, color) in enumerate(self.colors):
            x_pos = padding + i * (box_size + padding)
            
            # Draw box with shadow
            shadow_offset = 5
            cv2.rectangle(frame, (x_pos + shadow_offset, y_pos + shadow_offset),
                         (x_pos + box_size + shadow_offset, y_pos + box_size + shadow_offset),
                         (0, 0, 0), -1)
            
            # Draw main box
            cv2.rectangle(frame, (x_pos, y_pos), (x_pos + box_size, y_pos + box_size),
                         color, -1)
            
            # Highlight selected
            if i == self.selected_color_index:
                cv2.rectangle(frame, (x_pos - 5, y_pos - 5),
                             (x_pos + box_size + 5, y_pos + box_size + 5),
                             (255, 255, 255), 4)
            
            # Hover indicator
            if i == self.hover_color_index and self.hover_start_time:
                elapsed = time.time() - self.hover_start_time
                progress = min(elapsed / self.config.hover_duration, 1.0)
                bar_width = int(box_size * progress)
                cv2.rectangle(frame, (x_pos, y_pos + box_size + 10),
                             (x_pos + bar_width, y_pos + box_size + 15),
                             (0, 255, 0), -1)
            
            # Label
            cv2.putText(frame, name, (x_pos, y_pos + box_size + 35),
                       self.font, 0.5, (255, 255, 255), 1)
    
    def check_color_hover(self, x: int, y: int):
        """Check if cursor is hovering over color box"""
        box_size = self.config.color_box_size
        padding = self.config.color_box_padding
        y_pos = padding
        
        for i in range(len(self.colors)):
            x_pos = padding + i * (box_size + padding)
            
            if x_pos <= x <= x_pos + box_size and y_pos <= y <= y_pos + box_size:
                if self.hover_color_index != i:
                    self.hover_color_index = i
                    self.hover_start_time = time.time()
                else:
                    # Check if hover duration met
                    if time.time() - self.hover_start_time >= self.config.hover_duration:
                        self.selected_color_index = i
                        self.drawing_color = self.colors[i][1]
                        self.hover_start_time = None
                        self.hover_color_index = None
                return
        
        # Not hovering over any box
        self.hover_color_index = None
        self.hover_start_time = None
    
    def draw_ui_panel(self, frame: np.ndarray):
        """Draw stats and info panel"""
        h, w = frame.shape[:2]
        panel_height = 150
        panel_y = h - panel_height
        
        # Semi-transparent panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_y), (w, h), (40, 40, 40), -1)
        frame = cv2.addWeighted(overlay, self.config.ui_alpha, frame, 1 - self.config.ui_alpha, 0)
        
        # FPS
        fps = self.fps_counter.update()
        cv2.putText(frame, f"FPS: {int(fps)}", (20, panel_y + 30),
                   self.font, 0.7, (0, 255, 0), 2)
        
        # Drawing stats
        total_dist = self.recorder.total_distance
        avg_speed = self.recorder.get_average_speed()
        cv2.putText(frame, f"Distance: {int(total_dist)}px", (20, panel_y + 60),
                   self.font, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Speed: {int(avg_speed)}px/s", (20, panel_y + 90),
                   self.font, 0.6, (255, 255, 255), 1)
        
        # Brush size indicator
        cv2.putText(frame, f"Brush: {self.brush_size}px", (250, panel_y + 30),
                   self.font, 0.6, (255, 255, 255), 1)
        cv2.circle(frame, (330, panel_y + 22), self.brush_size, self.drawing_color, -1)
        
        # Modes
        modes = []
        if self.ai_mode:
            modes.append("AI:ON")
        else:
            modes.append("AI:OFF")
        if self.mirror_mode:
            modes.append("MIRROR")
        
        mode_text = " | ".join(modes) if modes else "Normal"
        cv2.putText(frame, mode_text, (250, panel_y + 60),
                   self.font, 0.6, (0, 255, 255), 2)
        
        # Theme
        theme_name = self.config.themes[self.theme]['name']
        cv2.putText(frame, f"Theme: {theme_name}", (250, panel_y + 90),
                   self.font, 0.6, (200, 200, 200), 1)
        
        # Shape detection feedback
        if self.last_detected_shape and time.time() - self.shape_display_time < 2:
            cv2.putText(frame, f"Shape: {self.last_detected_shape}", (500, panel_y + 30),
                       self.font, 0.8, (0, 255, 0), 2)
        
        # Controls hint
        cv2.putText(frame, "Q:Quit C:Clear A:AI S:Save L:Load R:Replay 1-8:Themes +/-:Brush", (450, panel_y + 90),
                   self.font, 0.45, (150, 150, 150), 1)
        
        return frame
    
    def save_canvas(self):
        """Save current canvas to file"""
        cv2.imwrite(self.save_file, self.canvas)
        print(f"[SAVED] Canvas saved to {self.save_file}")
    
    def load_canvas(self):
        """Load canvas from file"""
        if os.path.exists(self.save_file):
            self.canvas = cv2.imread(self.save_file)
            if self.canvas is None:
                print(f"[ERROR] Failed to load {self.save_file}")
                self.canvas = np.zeros((self.config.cam_height, self.config.cam_width, 3), np.uint8)
            else:
                print(f"[LOADED] Canvas loaded from {self.save_file}")
        else:
            print(f"[WARNING] No saved file found: {self.save_file}")
    
    def replay_drawing(self):
        """Replay recorded strokes"""
        print("[REPLAY] Replaying drawing...")
        temp_canvas = np.zeros_like(self.canvas)
        
        for frame_canvas in self.recorder.replay(temp_canvas, speed_multiplier=3.0):
            # Apply theme background
            display_canvas = self.apply_theme_background(frame_canvas)
            
            cv2.putText(display_canvas, "REPLAY MODE - Press any key to stop",
                       (50, 50), self.font, 1, (0, 255, 255), 2)
            cv2.imshow("🎨 Futuristic AI Whiteboard", display_canvas)
            
            if cv2.waitKey(20) != -1:
                break
        
        print("[REPLAY] Replay finished")
    
    def run(self):
        """Main application loop"""
        while True:
            success, frame = self.cap.read()
            if not success:
                print("[ERROR] Camera error")
                break
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands.process(rgb_frame)
            
            # Apply theme background to canvas
            themed_canvas = self.apply_theme_background(self.canvas)
            
            # Process hand tracking
            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    # Detect gesture
                    gesture_type, gesture_data = self.detect_gesture(hand_landmarks, w, h)
                    
                    # Handle gestures
                    if gesture_type == "palm":
                        # Clear canvas
                        self.canvas = np.zeros_like(self.canvas)
                        self.recorder.clear()
                        self.prev_point = None
                        cv2.putText(frame, "CANVAS CLEARED", (w//2 - 150, h//2),
                                   self.font, 1.5, (0, 0, 255), 3)
                    
                    elif gesture_type == "pointer":
                        # Move cursor without drawing (index + middle finger)
                        point = gesture_data
                        
                        # Check color palette hover
                        self.check_color_hover(point[0], point[1])
                        
                        # Finish current stroke if was drawing
                        if self.is_drawing:
                            # AI shape detection
                            if self.ai_mode and self.recorder.current_stroke:
                                stroke_points = [p[0] for p in self.recorder.current_stroke]
                                result_shape = self.shape_detector.detect_and_beautify(stroke_points)
                                
                                if result_shape:
                                    shape_name, perfect_points = result_shape
                                    self.last_detected_shape = shape_name
                                    self.shape_display_time = time.time()
                                    
                                    # Clear old stroke and draw perfect shape
                                    if len(self.recorder.current_stroke) > 0:
                                        for pt_data in self.recorder.current_stroke:
                                            cv2.circle(self.canvas, pt_data[0], pt_data[2] + 2,
                                                     (0, 0, 0), -1)
                                    
                                    # Draw perfect shape
                                    if len(perfect_points) > 1:
                                        cv2.polylines(self.canvas, [perfect_points], False,
                                                    self.drawing_color, self.brush_size, cv2.LINE_AA)
                                        
                                        if self.mirror_mode:
                                            mirror_points = perfect_points.copy()
                                            mirror_points[:, 0] = w - mirror_points[:, 0]
                                            cv2.polylines(self.canvas, [mirror_points], False,
                                                        self.drawing_color, self.brush_size, cv2.LINE_AA)
                            
                            self.recorder.finish_stroke()
                            self.is_drawing = False
                        
                        self.prev_point = None
                        
                        # Draw pointer cursor (different from drawing cursor)
                        cv2.circle(frame, point, 15, (255, 255, 0), 2)
                        cv2.circle(frame, point, 5, (255, 255, 0), -1)
                    
                    elif gesture_type == "draw":
                        # Draw with index finger only
                        point = gesture_data
                        
                        # Check color palette hover
                        self.check_color_hover(point[0], point[1])
                        
                        # Draw
                        if self.prev_point:
                            # Main stroke
                            cv2.line(self.canvas, self.prev_point, point,
                                   self.drawing_color, self.brush_size, cv2.LINE_AA)
                            
                            # Mirror mode
                            if self.mirror_mode:
                                mirror_prev = (w - self.prev_point[0], self.prev_point[1])
                                mirror_curr = (w - point[0], point[1])
                                cv2.line(self.canvas, mirror_prev, mirror_curr,
                                       self.drawing_color, self.brush_size, cv2.LINE_AA)
                            
                            # Record stroke
                            self.recorder.add_point(point, self.drawing_color, self.brush_size)
                        
                        self.prev_point = point
                        self.is_drawing = True
                        
                        # Draw cursor - YELLOW DOT
                        cv2.circle(frame, point, self.brush_size + 5, self.drawing_color, 2)
                        cv2.circle(frame, point, 3, self.drawing_color, -1)
                    
                    # Draw hand skeleton
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks,
                                                   self.mp_hands.HAND_CONNECTIONS)
            else:
                # No hand detected - finish stroke if drawing
                if self.is_drawing:
                    # AI shape detection when lifting finger
                    if self.ai_mode and self.recorder.current_stroke:
                        stroke_points = [p[0] for p in self.recorder.current_stroke]
                        result_shape = self.shape_detector.detect_and_beautify(stroke_points)
                        
                        if result_shape:
                            shape_name, perfect_points = result_shape
                            self.last_detected_shape = shape_name
                            self.shape_display_time = time.time()
                            
                            # Clear old stroke and draw perfect shape
                            if len(self.recorder.current_stroke) > 0:
                                for pt_data in self.recorder.current_stroke:
                                    cv2.circle(self.canvas, pt_data[0], pt_data[2] + 2,
                                             (0, 0, 0), -1)
                            
                            # Draw perfect shape
                            if len(perfect_points) > 1:
                                cv2.polylines(self.canvas, [perfect_points], False,
                                            self.drawing_color, self.brush_size, cv2.LINE_AA)
                                
                                if self.mirror_mode:
                                    mirror_points = perfect_points.copy()
                                    mirror_points[:, 0] = w - mirror_points[:, 0]
                                    cv2.polylines(self.canvas, [mirror_points], False,
                                                self.drawing_color, self.brush_size, cv2.LINE_AA)
                    
                    self.recorder.finish_stroke()
                    self.is_drawing = False
                self.prev_point = None
            
            # Apply glow effect periodically
            if len(self.recorder.current_stroke) % 5 == 0 and len(self.recorder.current_stroke) > 0:
                self.canvas = self.apply_glow_effect(self.canvas, self.drawing_color, self.brush_size)
            
            # Update themed canvas after drawing
            themed_canvas = self.apply_theme_background(self.canvas)
            
            # Determine display mode based on theme
            is_canvas_only = self.config.themes[self.theme]['canvas_only']
            
            if is_canvas_only:
                # Canvas-only mode (like Paint app) - show only the drawing surface
                combined = themed_canvas.copy()
                
                # Draw minimal cursor indicator on canvas
                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        gesture_type, gesture_data = self.detect_gesture(hand_landmarks, w, h)
                        
                        if gesture_type == "draw":
                            point = gesture_data
                            # Drawing cursor - YELLOW DOT
                            cv2.circle(combined, point, self.brush_size + 3, self.drawing_color, 1)
                            cv2.circle(combined, point, 2, self.drawing_color, -1)
                        elif gesture_type == "pointer":
                            point = gesture_data
                            # Pointer cursor (index + middle finger)
                            cv2.circle(combined, point, 12, (255, 255, 0), 2)
                            cv2.circle(combined, point, 4, (255, 255, 0), -1)
            else:
                # Combined mode - show camera feed with canvas overlay
                combined = cv2.addWeighted(frame, 0.6, themed_canvas, 0.6, 0)
            
            # Draw UI elements
            self.draw_color_palette(combined)
            combined = self.draw_ui_panel(combined)
            
            # Display
            cv2.imshow("Futuristic AI Whiteboard", combined)
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.canvas = np.zeros_like(self.canvas)
                self.recorder.clear()
                print("[CLEAR] Canvas cleared")
            elif key == ord('a'):
                self.ai_mode = not self.ai_mode
                print(f"[AI] AI Mode: {'ON' if self.ai_mode else 'OFF'}")
            elif key == ord('m'):
                self.mirror_mode = not self.mirror_mode
                print(f"[MIRROR] Mirror Mode: {'ON' if self.mirror_mode else 'OFF'}")
            elif key == ord('1'):
                self.theme = 'light'
                print("[THEME] Light Gray theme")
            elif key == ord('2'):
                self.theme = 'dark'
                print("[THEME] Dark theme")
            elif key == ord('3'):
                self.theme = 'grid'
                print("[THEME] Grid theme")
            elif key == ord('4'):
                self.theme = 'whiteboard'
                print("[THEME] Whiteboard theme")
            elif key == ord('5'):
                self.theme = 'blackboard'
                print("[THEME] Blackboard theme")
            elif key == ord('6'):
                self.theme = 'blue'
                print("[THEME] Blue Paper theme")
            elif key == ord('7'):
                self.theme = 'vintage'
                print("[THEME] Vintage theme")
            elif key == ord('8'):
                self.theme = 'neon'
                print("[THEME] Neon Night theme")
            elif key == ord('s'):
                self.save_canvas()
            elif key == ord('l'):
                self.load_canvas()
            elif key == ord('r'):
                self.replay_drawing()
            elif key == ord('+') or key == ord('='):
                self.brush_size = min(self.brush_size + 2, self.config.max_brush_size)
                print(f"[BRUSH] Brush size: {self.brush_size}")
            elif key == ord('-') or key == ord('_'):
                self.brush_size = max(self.brush_size - 2, self.config.min_brush_size)
                print(f"[BRUSH] Brush size: {self.brush_size}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        app = FuturisticWhiteboard()
        app.run()
    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
