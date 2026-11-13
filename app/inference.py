import os
import argparse
import gc
from PIL import Image
import torch

from segmentation.segment_graph import images2points



def resize_manuscript_images(manuscript_path, target_longest_side=3500):
    """Write ``images_resized/<page>.jpg`` for every uploaded image.

    Returns the page ids written, or None when the upload has no ``images/``.
    """
    source_images_path = os.path.join(manuscript_path, "images")
    # We will save processed (and potentially resized) images here
    # to avoid modifying source files while iterating over them.
    resized_images_path = os.path.join(manuscript_path, "images_resized")

    try:
        # Create the target folder
        os.makedirs(resized_images_path, exist_ok=True)
        
        # Verify source exists
        if not os.path.exists(source_images_path):
            print(f"Error: Source directory {source_images_path} not found.")
            return None

    except Exception as e:
        print(f"An error occurred setting up directories: {e}")
        return None

    # Valid image extensions to look for
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.AVIF', '.avif', '.jp2'}

    # Get list of files in the directory
    files = [f for f in os.listdir(source_images_path) if os.path.isfile(os.path.join(source_images_path, f))]

    print(f"Found {len(files)} files in {source_images_path}...")
    written_page_ids = []

    for filename in files:
        # Skip non-image files based on extension
        ext = os.path.splitext(filename)[1].lower()
        if ext not in valid_extensions:
            continue

        base_filename = os.path.splitext(filename)[0]
        file_path = os.path.join(source_images_path, filename)

        try:
            # Open the image from the folder
            with Image.open(file_path) as image:
                
                width, height = image.size
                
                # 1. VALIDATION: Check if image is too small for CV tasks
                # If both dimensions are smaller than 600, we reject the image.
                if width < 600 and height < 600:
                    raise ValueError(f"Image resolution too low ({width}x{height}). Both dimensions are < 600px.")

                
                # Check if the longest side exceeds the target
                if max(width, height) > target_longest_side:
                    
                    # Calculate scaling factor
                    scale_factor = target_longest_side / max(width, height)
                    
                    # Calculate new dimensions
                    new_width = int(width * scale_factor)
                    new_height = int(height * scale_factor)
                    
                    # Handle Resampling filter compatibility
                    try:
                        resampling_filter = Image.Resampling.LANCZOS
                    except AttributeError:
                        resampling_filter = Image.LANCZOS

                    print(f"Downscaling '{filename}': ({width}x{height}) -> ({new_width}x{new_height})")
                    image = image.resize((new_width, new_height), resampling_filter)
                    
                else:
                    print(f"Image '{filename}' is within limits ({width}x{height}). Keeping original size.")
                    

                # Standardize Color Mode
                if image.mode in ("RGBA", "P", "LA"):
                    image = image.convert("RGB")

                # Save processed image to the NEW folder
                new_filename = f"{base_filename}.jpg"
                save_path = os.path.join(resized_images_path, new_filename)
                
                image.save(save_path, "JPEG")
                written_page_ids.append(base_filename)
                print(f"Processed: {new_filename}")

        except Exception as img_err:
            # This block catches the ValueError raised above and prints the message
            print(f"Failed to process image {filename}: {img_err}")
            continue

    return written_page_ids


def process_new_manuscript(manuscript_path, target_longest_side=3500, min_distance=20, run_detection=True):
    """Resize the uploaded images and, unless ``run_detection`` is False, run
    CRAFT over every page at once (the legacy bulk path).

    The app uploads with ``run_detection=False``: pages are then detected just
    in time by ``craft_detection.ensure_page_detected``.
    """
    if resize_manuscript_images(manuscript_path, target_longest_side=target_longest_side) is None:
        return
    if not run_detection:
        return
    resized_images_path = os.path.join(manuscript_path, "images_resized")

    # Point the inference function to the new resized/processed folder
    print("Running images2points on processed folder...")
    # --- MODIFIED: Pass min_distance ---
    images2points(resized_images_path, min_distance=min_distance) 
    
    # Cleanup resources
    torch.cuda.empty_cache()
    gc.collect()

    print("Processing complete.")





# if __name__ == "__main__":
#     # 1. Parse standard CLI arguments4
#     parser = argparse.ArgumentParser(description="GNN Layout Analysis Inference")
#     parser.add_argument("--manuscript_path", type=str, default="./input_manuscripts/sample_manuscript_1", help="Path to the manuscript directory")
#     args = parser.parse_args()

#     # the data preparation.yaml is tied to the model_checkpoint used.
#     args.model_checkpoint = "./pretrained_gnn/v2.pt"
#     args.dataset_config_path = "./pretrained_gnn/gnn_preprocessing_v2.yaml"

#     # -- Hyperparameters
#     args.visualize = True
#     args.BINARIZE_THRESHOLD = 0.5098
#     args.BBOX_PAD_V = 0.7
#     args.BBOX_PAD_H = 0.5
#     args.CC_SIZE_THRESHOLD_RATIO = 0.4

#     process_new_manuscript(args.manuscript_path)
#     run_gnn_inference(args)



