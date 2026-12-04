import autolabel
import train
import inference



# Change these paths to your own recordings
VIDEO_PATHS = [
    "path/to/videos/Test_1.mp4",
    "path/to/videos/Test_2.mp4",
    "path/to/videos/Test_3.mp4",
    "path/to/videos/Test_4.mp4",
]

autolabel.run_tracking(VIDEO_PATHS)




DATASET_ROOT = "path/to/dataset"  # folder with the labeled person crops
SUBFOLDERS = ["combined_test"]
TEST_IMAGE = "test.jpg"  # change to your test image path

# Step 1: Train the model
train.run_training(DATASET_ROOT, SUBFOLDERS)

# Step 2: Load class mapping and model
idx_to_class = inference.load_class_mapping()
num_classes = len(idx_to_class)
model = inference.load_model(num_classes)

# Step 3: Run inference on a test image
predicted_id = inference.infer(TEST_IMAGE, model, idx_to_class)
print("Predicted ID for", TEST_IMAGE, ":", predicted_id)
