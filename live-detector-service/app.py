import os
import base64
import json
import time
import datetime
import cv2
import numpy as np
from flask import Flask, request, jsonify
from google.cloud import storage
import logging
from flask_cors import CORS
from collections import deque
import threading 


app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}}) 


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


PROJECT_ID = "stone-poetry-468713-b3"

GCS_CF_INPUT_BUCKET = "cloud-native-ai-videos-central-cloud-native-ai" 

MOTION_THRESHOLD = 500
CLIP_FPS = 10.0 
BUFFER_PRE_MOTION_SECONDS = 1
BUFFER_POST_MOTION_SECONDS = 5
MAX_FRAMES_IN_BUFFER = int((BUFFER_PRE_MOTION_SECONDS + BUFFER_POST_MOTION_SECONDS) * CLIP_FPS)

COOLDOWN_AFTER_CLIP_UPLOAD_SECONDS = 30 


previous_frame_gray = None
last_clip_upload_time = 0
frame_buffer = deque(maxlen=MAX_FRAMES_IN_BUFFER) 
is_recording_motion = False
motion_start_time = 0
frame_width = 0
frame_height = 0


storage_client = storage.Client()


def create_and_upload_clip_task(frames_to_save, user_email):
    """
    Background task to create a video clip and upload it to GCS.
    The Cloud Function (trigger-video-processing) will then pick it up.
    """
    global last_clip_upload_time

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_filename = f"/tmp/motion_event_{timestamp}.mp4"
    gcs_blob_name = f"motion_clips/webcam_event_{timestamp}.mp4" # Subfolder for webcam clips
    gcs_uri = f"gs://{GCS_CF_INPUT_BUCKET}/{gcs_blob_name}"

    logging.info(f"Starting background task: Creating clip {output_filename} for user {user_email}")

    
    if not frames_to_save or not frame_width or not frame_height:
        logging.error("Cannot create clip: No frames or dimensions available.")
        return

    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = None 

    try:
        video_writer = cv2.VideoWriter(output_filename, fourcc, CLIP_FPS, (frame_width, frame_height))
        if not video_writer.isOpened():
            logging.error(f"Failed to open VideoWriter for {output_filename}. Check codec support.")
            raise IOError("VideoWriter failed to open") 

        for frame_to_write in frames_to_save: 
            video_writer.write(frame_to_write)
        video_writer.release() 
        logging.info(f"Clip saved locally: {output_filename} with {len(frames_to_save)} frames.")

        
        logging.info(f"Uploading clip to {gcs_uri}")
        bucket = storage_client.bucket(GCS_CF_INPUT_BUCKET)
        blob = bucket.blob(gcs_blob_name)

        
        metadata = {'user_email': user_email}
        blob.metadata = metadata
        

        blob.upload_from_filename(output_filename)
        logging.info(f"✅ Clip uploaded to GCS: {gcs_uri} with user_email metadata: {user_email}.")

        last_clip_upload_time = time.time() 
        
    except Exception as e:
        logging.error(f"❌ Error during clip creation/upload for {output_filename}: {e}", exc_info=True)
    finally:
        
        if video_writer is not None and video_writer.isOpened():
            video_writer.release()
        
        if os.path.exists(output_filename):
            try:
                os.remove(output_filename)
                logging.info(f"Cleaned up local file: {output_filename}")
            except Exception as e:
                logging.error(f"Error cleaning up local file {output_filename}: {e}")


@app.route('/detect', methods=['POST', 'OPTIONS'])
def detect_endpoint():
    global previous_frame_gray, last_clip_upload_time, frame_buffer, \
           is_recording_motion, motion_start_time, frame_width, frame_height

    
    if request.method == 'OPTIONS':
        
        logging.info("Received OPTIONS preflight request.")
        response = jsonify({}) 
        response.headers.add('Access-Control-Allow-Origin', '*') 
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS') 
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type, X-User-Email') 
        response.headers.add('Access-Control-Max-Age', '3600') 
        return response, 204 # 

    
    elif request.method == 'POST':
        logging.info("Received POST request.")
        
        
        response_headers = {'Access-Control-Allow-Origin': '*'}

        if not request.is_json:
            logging.error("Request was not JSON")
            return (jsonify({"error": "Request must be JSON"}), 400, response_headers)

        data = request.get_json()
        image_b64 = data.get('image_data')
        user_email = data.get('email')

        if not image_b64 or not user_email:
            logging.error(f"Missing image_data or email in request. Data keys: {data.keys()}")
            return (jsonify({"error": "Missing image_data or email"}), 400, response_headers)

        try:
            
            nparr = np.frombuffer(base64.b64decode(image_b64), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                logging.error("Could not decode image from base64 data")
                return (jsonify({"error": "Could not decode image"}), 400, response_headers)

            
            if frame_width == 0:
                frame_height, frame_width, _ = frame.shape
                logging.info(f"Set frame dimensions: {frame_width}x{frame_height}")

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)

            current_time = time.time()
            motion_detected_this_frame = False

            if previous_frame_gray is not None:
                frame_delta = cv2.absdiff(previous_frame_gray, gray_frame)
                thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
                thresh = cv2.dilate(thresh, None, iterations=2)
                contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                motion_detected_this_frame = any(cv2.contourArea(c) > MOTION_THRESHOLD for c in contours)

            previous_frame_gray = gray_frame 

            
            response_message = "No motion"

            if motion_detected_this_frame:
                if not is_recording_motion:
                    logging.info(f"Motion detected - Starting to buffer for {user_email}.")
                    is_recording_motion = True
                    motion_start_time = current_time 
                response_message = "Motion detected. Buffering..."
                
            else: 
                if is_recording_motion:
                    
                    if (current_time - motion_start_time) < BUFFER_POST_MOTION_SECONDS:
                        response_message = "Motion stopped. Still buffering..."
                    else:
                        logging.info("Motion ended and post-motion buffer time elapsed.")
                        is_recording_motion = False 
                        
                        if (current_time - last_clip_upload_time) > COOLDOWN_AFTER_CLIP_UPLOAD_SECONDS:
                            logging.info("Initiating clip creation and upload in background.")
                            
                            frames_to_process = list(frame_buffer) 
                            thread = threading.Thread(
                                target=create_and_upload_clip_task, 
                                args=(frames_to_process, user_email) 
                            )
                            thread.start()
                            response_message = "Motion event completed. Clip sent for analysis!"
                            
                            frame_buffer.clear()
                        else:
                            response_message = "Motion event completed. On cooldown."
                            frame_buffer.clear() 
                else:
                    response_message = "No motion detected"

            
            if is_recording_motion or (current_time - motion_start_time) < BUFFER_POST_MOTION_SECONDS:
                 frame_buffer.append(frame) 

            return (jsonify({"status": "success", "message": response_message}), 200, response_headers)

        except Exception as e:
            logging.error(f"❌ Backend processing error: {e}", exc_info=True) # Log full traceback
            return (jsonify({"error": "An internal server error occurred.", "details": str(e)}), 500, response_headers)

    
    return ('Method Not Allowed', 405)


if __name__ == '__main__':
    
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=True)