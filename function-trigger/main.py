import functions_framework
import json
from google.cloud import pubsub_v1
from google.cloud import storage   
import logging

publisher = pubsub_v1.PublisherClient()
storage_client = storage.Client()     

project_id = "stone-poetry-468713-b3"
topic_id = "video-classification-topic"
topic_path = publisher.topic_path(project_id, topic_id)

logging.basicConfig(level=logging.INFO)

@functions_framework.cloud_event
def trigger_video_processing(cloud_event):
    """Triggered by a Cloud Storage event."""
    logging.info("Function started execution.")
    data = cloud_event.data
    bucket_name = data["bucket"]
    file_name = data["name"]
    user_email = "default_email@example.com"

    logging.info(f"Received event for gs://{bucket_name}/{file_name}")

    try:
        
        bucket = storage_client.get_bucket(bucket_name) 
        blob = bucket.get_blob(file_name) 
        if blob and blob.metadata and 'user_email' in blob.metadata: 
            user_email = blob.metadata['user_email'] 
            print(f"Found user_email in metadata: {user_email}") 
        else: 
            print(f"Warning: user_email metadata not found on gs://{bucket_name}/{file_name}") 
        

        message_data = json.dumps({
            "bucket": bucket_name,
            "name": file_name,
            "user_email": user_email
        })

        future = publisher.publish(topic_path, data=message_data.encode("utf-8"))
        print(f"Published message for file {file_name} (email: {user_email}). ID: {future.result()}")

    except Exception as e:
        print(f"Error processing file gs://{bucket_name}/{file_name}: {e}")

    logging.info("Function finished execution (All clients active).")