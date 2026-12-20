import mlflow
import os
import glob

# Opt out of MLflow filesystem tracking backend maintenance exception
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

# Initialize MLflow tracking to a relative directory
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Pneumonia_Detection_XRay")

def register_dataset():
    print("Starting dataset registration...")
    with mlflow.start_run(run_name="Dataset_Registration"):
        # Use relative paths for CI/CD compatibility
        labels_path = 'data/stage_2_train_labels.csv'
        if os.path.exists(labels_path):
            mlflow.log_artifact(labels_path, artifact_path="dataset/labels")
            print(f"Labels successfully registered to MLflow from: {labels_path}")
        else:
            print(f"Warning: Labels not found at {labels_path}")

        # Use relative path for images
        images_path = 'train_images/stage_2_train_images_20pct'
        if os.path.exists(images_path):
            print(f"Scanning directory: {images_path} for DICOM files...")
            dcm_files = glob.glob(os.path.join(images_path, '*.dcm'))
            total_files = len(dcm_files)
            print(f"Found {total_files} images to register. Initializing MLflow artifact upload...")
            
            # Log individual files or log artifacts with tracking messages
            mlflow.log_artifacts(images_path, artifact_path="dataset/train_images")
            
            # Print confirmation and verified metrics
            print(f"Successfully uploaded and registered all {total_files} images under 'dataset/train_images'!")
        else:
            print(f"Warning: Training images not found at {images_path}")

if __name__ == "__main__":
    register_dataset()
