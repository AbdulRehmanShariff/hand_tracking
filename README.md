# Hand Tracking Application

This is a highly accurate hand tracking application that uses OpenCV to detect and track multiple hands simultaneously using a webcam, while filtering out non-hand objects.

## Requirements

- Python 3.6 or higher
- OpenCV (`pip install opencv-python`)
- NumPy (`pip install numpy`)

## How to Run

1. Make sure you have Python, OpenCV, and NumPy installed
2. Run the script:
   ```
   python hand_tracking.py
   ```
3. Place one or both hands in front of the camera
4. Press 'q' to quit the application

## Features

- **Multi-hand tracking**: Tracks up to 2 hands simultaneously
- **Precise hand detection**: Uses multiple criteria to accurately identify hands and filter out non-hand objects
- **Finger counting**: Detects and counts fingers for each hand
- **Visual feedback**: Shows hand contours, fingertips, and finger count
- **Performance metrics**: Displays FPS and number of hands detected
- **Hand labeling**: Clearly labels detected hands in the video feed

## How It Works

This application uses a comprehensive approach to accurately detect hands and reject non-hand objects:

1. **Background Subtraction**: Detects moving objects in the frame
2. **Skin Color Detection**: Uses YCrCb color space for better skin detection
3. **Area Filtering**: Rejects objects that are too small or too large to be hands
4. **Shape Analysis**: Uses multiple shape metrics to identify hand-like contours:
   - Solidity (ratio of contour area to convex hull area)
   - Aspect ratio (width to height ratio)
   - Convexity defects (finger valleys)
   - Circularity (area to perimeter ratio)
5. **Finger Detection**: Requires a minimum number of valid finger valleys
6. **Point Clustering**: Groups fingertip points to avoid duplicates

The application shows two windows:
- Main window with the camera feed and hand tracking visualization
- Hand Mask window showing the binary mask used for detection

## Adjusting for Different Environments

If the hand detection is not working well, you can adjust these parameters in the `HandDetector` class:

```python
# YCrCb color thresholds for skin detection
self.lower_skin = np.array([0, 135, 85], dtype=np.uint8)
self.upper_skin = np.array([255, 180, 135], dtype=np.uint8)

# Area thresholds (in pixels)
self.min_hand_area = 5000
self.max_hand_area = 50000

# Shape parameters
self.min_solidity = 0.65
self.max_solidity = 0.92
self.min_aspect_ratio = 0.5
self.max_aspect_ratio = 1.5
```

Try adjusting these values based on your:
- Lighting conditions
- Skin tone
- Distance from camera
- Camera quality
- Background complexity

## Troubleshooting

- **No hands detected**: Try moving your hands slowly in front of the camera
- **False detections**: Increase the `min_hand_area` value or adjust the shape parameters
- **Poor skin detection**: Adjust the skin color thresholds for your lighting and skin tone
- **Hands not distinguished**: Make sure your hands are clearly separated
- **Laggy performance**: Reduce the camera resolution in the code
- **Camera not found**: Make sure your webcam is properly connected and not being used by another application 