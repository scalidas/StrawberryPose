import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs

# Setup output directory
output_dir = os.path.join("data", "realsense_capture")
os.makedirs(output_dir, exist_ok=True)
timestamp = time.strftime("%Y%m%d_%H%M%S")
bag_filename = os.path.join(output_dir, f"recording_{timestamp}.db3")

# 1. Configure RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()

# Enable RGB and Depth streams (640x480 @ 30fps is standard across D400 series)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Enable recording to a .bag file (stores lossless raw RGB + Depth + metadata)
config.enable_record_to_file(bag_filename)

# Start streaming
profile = pipeline.start(config)

# Create an align object to map depth frames to the color viewport
align = rs.align(rs.stream.color)
colorizer = rs.colorizer()  # For visualizing depth in color

print(f"Recording video to: {bag_filename}")
print("Controls: Press 's' to save RGB+Depth images | Press 'q' to stop and quit")

img_count = 0

try:
    while True:
        # Wait for a coherent pair of frames
        frames = pipeline.wait_for_frames()

        # Align depth frame to color frame
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        # Convert images to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())  # 16-bit raw depth (mm)
        color_image = np.asanyarray(color_frame.get_data())  # 8-bit BGR image

        # Colorize depth for display purposes only
        depth_colormap = np.asanyarray(colorizer.colorize(depth_frame).get_data())

        # Stack RGB and Depth horizontally for preview
        preview = np.hstack((color_image, depth_colormap))
        cv2.imshow("RealSense RGB-D (Press 's' to save image, 'q' to quit)", preview)

        key = cv2.waitKey(1) & 0xFF

        # Save individual RGB and raw 16-bit Depth PNGs
        if key == ord("s"):
            rgb_path = os.path.join(output_dir, f"rgb_{img_count:04d}.png")
            depth_path = os.path.join(output_dir, f"depth_{img_count:04d}.png")

            cv2.imwrite(rgb_path, color_image)
            # Save depth as 16-bit PNG to preserve exact millimeter values
            cv2.imwrite(depth_path, depth_image)

            print(f"Saved snapshot #{img_count:04d}")
            img_count += 1

        # Quit and finalize .bag file
        elif key == ord("q"):
            break

finally:
    print("Stopping pipeline and finalizing .bag file...")
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Done.")