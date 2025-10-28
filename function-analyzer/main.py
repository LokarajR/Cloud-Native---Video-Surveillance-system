import base64
import json
import os
import functions_framework
from google.cloud import videointelligence, storage, secretmanager
import cv2
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail
import logging
import datetime 


PROJECT_ID = "stone-poetry-468713-b3"
SECRET_NAME = "sendgrid-api-key"
FROM_EMAIL = "survillencevideo@gmail.com" 


video_client = videointelligence.VideoIntelligenceServiceClient()
storage_client = storage.Client()
secret_client = secretmanager.SecretManagerServiceClient()
sendgrid_api_key = None 


def get_secret(secret_name):
    """Fetches a secret from Google Cloud Secret Manager, caching it."""
    global sendgrid_api_key
    if sendgrid_api_key: 
        return sendgrid_api_key

    logging.info(f"Fetching secret: {secret_name}")
    try:
        resource_name = f"projects/{PROJECT_ID}/secrets/{secret_name}/versions/latest"
        response = secret_client.access_secret_version(request={"name": resource_name})
        secret_string = response.payload.data.decode("UTF-8")
        sendgrid_api_key = secret_string 
        logging.info("✅ Secret fetched successfully.")
        return secret_string
    except Exception as e:
        logging.error(f"❌ CRITICAL ERROR: Could not fetch secret '{secret_name}'. Error: {e}")
        return None 

def send_detection_email(to_email, secret_key, image_gcs_path, timestamp):
    """Constructs and sends an email alert using SendGrid."""
    if not secret_key:
        logging.error("❌ Cannot send email: SendGrid API key is missing.")
        return
    if not to_email:
        logging.error("❌ Cannot send email: Recipient email address is missing.")
        return

    logging.info(f"Attempting to send person detection email to {to_email}...")

    subject = f"ALERT: Person Detected in Surveillance Feed"
    
    public_image_url = f"https://storage.googleapis.com/{image_gcs_path.replace('gs://', '')}"

    html_content = f"""
    <h3>Person Detected!</h3>
    <p>A person was detected in your video feed at approximately {timestamp:.2f} seconds into the clip.</p>
    <p>Timestamp of alert: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p>Snapshot:</p>
    <img src="{public_image_url}" alt="Person Detection Snapshot" style="max-width: 100%;">
    <p>GCS Path: {image_gcs_path}</p>
    <p>This is an automated alert.</p>
    """

    message = Mail(
        from_email=FROM_EMAIL,
        to_emails=to_email, 
        subject=subject,
        html_content=html_content
    )

    try:
        sg = SendGridAPIClient(secret_key)
        response = sg.send(message)
        logging.info(f"✅ Email sent to {to_email}! Status code: {response.status_code}")
    except Exception as e:
        logging.error(f"❌ Error sending email via SendGrid to {to_email}: {e}")



@functions_framework.cloud_event
def process_video_event(cloud_event):
    """
    Triggered by Pub/Sub. Analyzes a video for people, extracts a frame,
    uploads it, and sends an email TO THE USER specified in the message.
    """
   
    api_key = get_secret(SECRET_NAME)
    if not api_key:
         
        return

    
    try:
        message_data_bytes = base64.b64decode(cloud_event.data["message"]["data"])
        message_data = json.loads(message_data_bytes)
    except Exception as e:
        logging.error(f"❌ Error decoding Pub/Sub message: {e}")
        return

    
    bucket_name = message_data.get("bucket")
    file_name = message_data.get("name")
    
    user_email_to_notify = message_data.get("user_email", None)

    if not bucket_name or not file_name:
        logging.error(f"❌ Missing bucket or name in Pub/Sub message: {message_data}")
        return
    if not user_email_to_notify:
        logging.error(f"❌ Missing user_email in Pub/Sub message: {message_data}. Cannot send notification.")
        

    gcs_uri = f"gs://{bucket_name}/{file_name}"
    logging.info(f"✔️ Received event for video: {gcs_uri} for user: {user_email_to_notify or 'Unknown'}")
    local_video_path = None 
    local_image_path = None

    try:
        
        logging.info(f"🤖 Submitting video for PERSON DETECTION...")
        features = [videointelligence.Feature.PERSON_DETECTION]
        operation = video_client.annotate_video(
            request={"features": features, "input_uri": gcs_uri}
        )
        result = operation.result(timeout=500) 

        person_detected = False
        first_timestamp_seconds = 0

        for annotation_result in result.annotation_results:
            if annotation_result.person_detection_annotations:
                person_detected = True
                logging.info(f"✅ PERSON DETECTED!")
                
                earliest_start = float('inf')
                for annotation in annotation_result.person_detection_annotations:
                    for track in annotation.tracks:
                         start_time = track.segment.start_time_offset
                         current_start_seconds = start_time.seconds + start_time.microseconds / 1e6
                         if current_start_seconds < earliest_start:
                             earliest_start = current_start_seconds
                first_timestamp_seconds = earliest_start if earliest_start != float('inf') else 0
                logging.info(f"  - First detected at {first_timestamp_seconds:.2f} seconds.")
                break 

        if not person_detected:
            logging.info("🚫 No person detected in this video clip.")
            return 

        

        
        logging.info(f"⬇️ Downloading video to extract frame...")
        source_bucket = storage_client.bucket(bucket_name)
        source_blob = source_bucket.blob(file_name)

        local_video_path = f"/tmp/{os.path.basename(file_name)}"
        source_blob.download_to_filename(local_video_path)

        
        cap = cv2.VideoCapture(local_video_path)
        if not cap.isOpened():
             logging.error(f"❌ Failed to open downloaded video: {local_video_path}")
             raise Exception(f"Failed to open video {local_video_path}") 

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = 25 
        frame_number = max(0, int(first_timestamp_seconds * fps)) 

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release() 

        if ret:
            local_image_path = f"/tmp/detected_frame_{os.path.basename(file_name)}.jpg"
            write_success = cv2.imwrite(local_image_path, frame)
            if not write_success:
                 logging.error(f"❌ Failed to write extracted frame locally: {local_image_path}")
                 raise Exception(f"Failed to write image {local_image_path}")

            logging.info(f"🖼️ Frame extracted and saved locally.")

            
            destination_blob_name = f"detections/frame_{os.path.basename(file_name)}.jpg"
            dest_blob = source_bucket.blob(destination_blob_name)
            dest_blob.upload_from_filename(local_image_path)
            
            dest_blob.make_public()
            image_gcs_path = f"gs://{bucket_name}/{destination_blob_name}"
            logging.info(f"⬆️ Uploaded detected frame to {image_gcs_path} and made public.")

           
            if user_email_to_notify: 
                send_detection_email(user_email_to_notify, api_key, image_gcs_path, first_timestamp_seconds)
            else:
                logging.warning("Skipping email notification because user_email was missing or invalid.")

        else:
            logging.error(f"❌ Could not read frame {frame_number} at timestamp {first_timestamp_seconds:.2f}s from video {file_name}.")

    except Exception as e:
        logging.error(f"❌ An error occurred during processing for {gcs_uri}: {e}", exc_info=True) # Log traceback

    finally:
        
        logging.info("Cleaning up temporary files...")
        if local_video_path and os.path.exists(local_video_path):
            try:
                os.remove(local_video_path)
                logging.info(f"Cleaned up {local_video_path}")
            except Exception as e:
                logging.error(f"Error cleaning up video file {local_video_path}: {e}")
        if local_image_path and os.path.exists(local_image_path):
            try:
                os.remove(local_image_path)
                logging.info(f"Cleaned up {local_image_path}")
            except Exception as e:
                logging.error(f"Error cleaning up image file {local_image_path}: {e}")