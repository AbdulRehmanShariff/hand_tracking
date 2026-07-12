import cv2
import numpy as np
import time
import math

class HandDetector:
    def __init__(self):
        # Initialize parameters for better skin detection
        # YCrCb color space often works better for skin detection
        self.lower_skin = np.array([0, 135, 85], dtype=np.uint8)
        self.upper_skin = np.array([255, 180, 135], dtype=np.uint8)
        
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
        
        # For storing the background model
        self.bg_model = None
        
        # Minimum hand area to filter out noise
        self.min_hand_area = 5000  # Adjust based on your camera and distance
        
        # Maximum hand area (to filter out large objects)
        self.max_hand_area = 50000  # Adjust based on your camera and distance
        
        # Maximum number of hands to track
        self.max_hands = 2
        
        # Store hand contours
        self.hand_contours = []
        
        # For tracking hands between frames
        self.prev_hand_centers = []
        
        # Hand shape parameters
        self.min_solidity = 0.65  # Minimum solidity for a hand
        self.max_solidity = 0.92  # Maximum solidity for a hand
        self.min_aspect_ratio = 0.5  # Minimum aspect ratio for a hand
        self.max_aspect_ratio = 1.5  # Maximum aspect ratio for a hand
        
        # For stabilizing detection
        self.detection_history = []
        self.history_size = 5
        
    def find_hands(self, img, draw=True):
        # Create a copy of the image
        img_copy = img.copy()
        h, w, _ = img.shape
        
        # Apply background subtraction to help isolate moving objects
        fg_mask = self.bg_subtractor.apply(img)
        
        # Convert to YCrCb color space (better for skin detection)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        
        # Create a binary mask for skin color
        skin_mask = cv2.inRange(ycrcb, self.lower_skin, self.upper_skin)
        
        # Combine motion and skin detection
        combined_mask = cv2.bitwise_and(skin_mask, fg_mask)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        combined_mask = cv2.erode(combined_mask, kernel, iterations=1)
        combined_mask = cv2.medianBlur(combined_mask, 5)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find potential hand contours (filter by area)
        potential_hands = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_hand_area < area < self.max_hand_area:
                potential_hands.append(cnt)
        
        # Sort by area (largest first)
        potential_hands = sorted(potential_hands, key=cv2.contourArea, reverse=True)
        
        # Store the hand contours
        self.hand_contours = []
        
        # Process each potential hand
        for i, contour in enumerate(potential_hands):
            if i >= self.max_hands:
                break
                
            # Calculate contour properties
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Calculate convexity and solidity
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            # Calculate aspect ratio using bounding box
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # Calculate convexity defects for finger detection
            hull_indices = cv2.convexHull(contour, returnPoints=False)
            has_defects = False
            finger_count = 0
            
            if len(hull_indices) > 3:
                try:
                    defects = cv2.convexityDefects(contour, hull_indices)
                    if defects is not None and len(defects) >= 4:  # Hands typically have at least 4 defects
                        has_defects = True
                        # Count defects with appropriate angles
                        valid_defects = 0
                        for i in range(defects.shape[0]):
                            s, e, f, d = defects[i, 0]
                            start = tuple(contour[s][0])
                            end = tuple(contour[e][0])
                            far = tuple(contour[f][0])
                            
                            # Calculate triangle sides
                            a = math.dist(end, start)
                            b = math.dist(far, start)
                            c = math.dist(end, far)
                            
                            # Calculate angle using cosine law
                            angle = math.degrees(math.acos((b**2 + c**2 - a**2) / (2*b*c) if 2*b*c != 0 else 1))
                            
                            # Angles less than 90 degrees are likely finger valleys
                            if angle < 90 and d > 10000:
                                valid_defects += 1
                        
                        # Hands typically have 4 or more valid defects
                        if valid_defects >= 3:
                            finger_count = valid_defects + 1
                except:
                    pass
            
            # Check if the contour is likely a hand based on multiple criteria
            is_hand = (
                self.min_solidity < solidity < self.max_solidity and  # Solidity check
                self.min_aspect_ratio < aspect_ratio < self.max_aspect_ratio and  # Aspect ratio check
                has_defects and  # Must have convexity defects (fingers)
                perimeter > 0 and area / (perimeter * perimeter) > 0.01  # Circularity check
            )
            
            if is_hand:
                self.hand_contours.append(contour)
                
                # Draw the contour if requested
                if draw:
                    # Use different colors for different hands
                    color = (0, 255, 0) if len(self.hand_contours) == 1 else (255, 0, 0)
                    
                    # Draw the hand contour
                    cv2.drawContours(img, [contour], -1, color, 2)
                    
                    # Draw the convex hull
                    cv2.drawContours(img, [hull], -1, (0, 255, 255), 1)
                    
                    # Find convex hull for finger detection
                    hull = cv2.convexHull(contour, returnPoints=False)
                    if len(hull) > 3:
                        try:
                            defects = cv2.convexityDefects(contour, hull)
                            if defects is not None:
                                # Store fingertip points
                                fingertips = []
                                
                                for i in range(defects.shape[0]):
                                    s, e, f, d = defects[i, 0]
                                    start = tuple(contour[s][0])
                                    end = tuple(contour[e][0])
                                    far = tuple(contour[f][0])
                                    
                                    # Calculate triangle sides
                                    a = math.dist(end, start)
                                    b = math.dist(far, start)
                                    c = math.dist(end, far)
                                    
                                    # Calculate angle using cosine law
                                    angle = math.degrees(math.acos((b**2 + c**2 - a**2) / (2*b*c) if 2*b*c != 0 else 1))
                                    
                                    # Angles less than 90 degrees are likely finger valleys
                                    if angle < 90 and d > 10000:
                                        cv2.circle(img, far, 5, [0, 0, 255], -1)  # Mark finger valleys
                                        
                                        # Store potential fingertips
                                        fingertips.append(start)
                                        fingertips.append(end)
                                
                                # Get unique fingertips by clustering close points
                                unique_fingertips = self._cluster_points(fingertips, 30)
                                
                                # Draw fingertips
                                for point in unique_fingertips:
                                    cv2.circle(img, point, 8, [255, 0, 255], -1)
                                
                                # Display finger count (fingertips are usually one more than valleys)
                                finger_count = min(5, len(unique_fingertips))  # Cap at 5 fingers
                                
                                # Get center of hand
                                moments = cv2.moments(contour)
                                if moments["m00"] != 0:
                                    cx = int(moments["m10"] / moments["m00"])
                                    cy = int(moments["m01"] / moments["m00"])
                                    
                                    # Display finger count near the hand
                                    cv2.putText(img, f'Fingers: {finger_count}', 
                                                (cx - 50, cy), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                                    
                                    # Display "HAND" label
                                    cv2.putText(img, "HAND", 
                                                (cx - 30, cy - 30), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        except:
                            pass
        
        # Show the mask in a separate window if requested
        if draw:
            # Create a colored mask for better visualization
            colored_mask = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)
            # Add a label to the mask window
            cv2.putText(colored_mask, "Hand Mask", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Hand Mask", colored_mask)
            
        return img
    
    def _cluster_points(self, points, threshold):
        """Cluster points that are close to each other"""
        if not points:
            return []
            
        clusters = []
        
        for point in points:
            # Check if point is close to any existing cluster
            found_cluster = False
            for i, cluster in enumerate(clusters):
                if math.dist(point, cluster) < threshold:
                    # Update cluster center
                    clusters[i] = (
                        (cluster[0] + point[0]) // 2,
                        (cluster[1] + point[1]) // 2
                    )
                    found_cluster = True
                    break
            
            # If not close to any cluster, create a new one
            if not found_cluster:
                clusters.append(point)
        
        return clusters
    
    def find_position(self, img, draw=True):
        """Find positions of all detected hands"""
        # List to store positions for all hands
        all_positions = []
        
        for i, contour in enumerate(self.hand_contours):
            # Initialize positions for this hand
            positions = []
            
            # Get the bounding rectangle of the hand
            x, y, w, h = cv2.boundingRect(contour)
            
            if draw:
                # Use different colors for different hands
                color = (255, 0, 0) if i == 0 else (0, 0, 255)
                cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            
            # Get the center of the hand
            moments = cv2.moments(contour)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                
                if draw:
                    cv2.circle(img, (cx, cy), 7, (0, 255, 255), -1)
                
                positions.append([0, cx, cy])  # 0 is the ID for the center point
            
            # Find the extreme points (top, bottom, left, right)
            extreme_top = tuple(contour[contour[:, :, 1].argmin()][0])
            extreme_bottom = tuple(contour[contour[:, :, 1].argmax()][0])
            extreme_left = tuple(contour[contour[:, :, 0].argmin()][0])
            extreme_right = tuple(contour[contour[:, :, 0].argmax()][0])
            
            if draw:
                cv2.circle(img, extreme_top, 5, (0, 255, 0), -1)
                cv2.circle(img, extreme_bottom, 5, (255, 0, 0), -1)
                cv2.circle(img, extreme_left, 5, (0, 0, 255), -1)
                cv2.circle(img, extreme_right, 5, (255, 255, 0), -1)
            
            positions.append([1, extreme_top[0], extreme_top[1]])
            positions.append([2, extreme_bottom[0], extreme_bottom[1]])
            positions.append([3, extreme_left[0], extreme_left[1]])
            positions.append([4, extreme_right[0], extreme_right[1]])
            
            # Add this hand's positions to the overall list
            all_positions.append(positions)
        
        return all_positions

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution (lower for better performance)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize FPS calculation variables
    previous_time = 0
    current_time = 0
    
    # Initialize hand detector
    detector = HandDetector()
    
    # Create a named window that can be resized by the user
    cv2.namedWindow("Hand Tracking", cv2.WINDOW_NORMAL)
    
    print("Starting hand tracking. Press 'q' to quit.")
    print("If hand detection is not working well, try adjusting lighting conditions.")
    print("This version supports tracking up to 2 hands simultaneously.")
    print("The detection has been optimized to only track hands, not other objects.")
    
    while True:
        # Read frame from webcam
        success, img = cap.read()
        
        if not success:
            print("Failed to grab frame")
            break
            
        # Mirror the image horizontally for more intuitive interaction
        img = cv2.flip(img, 1)
            
        # Find hands in the frame
        img = detector.find_hands(img)
        
        # Get position of hand features
        all_hand_positions = detector.find_position(img)
        
        # If hands are detected, print their positions
        if len(all_hand_positions) > 0:
            # Only print occasionally to avoid flooding the console
            if int(time.time() * 2) % 5 == 0:  # Print roughly every 2.5 seconds
                for i, positions in enumerate(all_hand_positions):
                    if positions:
                        print(f"Hand {i+1} center: {positions[0]}")
        
        # Calculate and display FPS
        current_time = time.time()
        fps = 1 / (current_time - previous_time) if (current_time - previous_time) > 0 else 0
        previous_time = current_time
        
        cv2.putText(
            img, 
            f"FPS: {int(fps)}", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (255, 0, 255), 
            2
        )
        
        # Display number of hands detected
        cv2.putText(
            img,
            f"Hands: {len(detector.hand_contours)}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 255),
            2
        )
        
        # Display instructions
        cv2.putText(
            img,
            "Press 'q' to quit",
            (img.shape[1] - 200, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        # Display the frame
        cv2.imshow("Hand Tracking", img)
        
        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 