import cv2
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

TEAM_MAP = {
    0: "BG", 1: "CSK", 2: "DC", 3: "GT", 4: "KKR",
    5: "LSG", 6: "MI", 7: "PBKS", 8: "RR", 9: "RCB", 10: "SRH"
}

CELL_W = 100
CELL_H = 75
IMAGE_SIZE = (800, 600)

# Path configuration
TEST_IMAGE_FOLDER = "../Create Labels/static/dataset"
ACTUAL_LABELS_CSV = "../Create Labels/outputs/labels.csv"
PREDICTIONS_CSV = "predictions.csv"


def draw_grid_and_labels(image_path, label_row, text_color=(0, 0, 255)):
    """Helper function to load an image, draw gridlines, and overlay a set of cell labels."""
    image = cv2.imread(image_path)
    if image is None:
        image = np.zeros((600, 800, 3), dtype=np.uint8)
    else:
        image = cv2.resize(image, IMAGE_SIZE)

    # Draw 8x8 Gridlines
    for i in range(9):
        cv2.line(image, (i * CELL_W, 0), (i * CELL_W, 600), (0, 255, 0), 1)
        cv2.line(image, (0, i * CELL_H), (800, i * CELL_H), (0, 255, 0), 1)

    # Overlay Labels for each of the 64 cells
    for idx in range(64):
        label_val = label_row[f'c{idx+1}']
        
        if pd.isna(label_val):
            label = 0
        else:
            label = int(float(label_val))

        row_idx = idx // 8
        col_idx = idx % 8

        x = col_idx * CELL_W + 25
        y = row_idx * CELL_H + 40

        team_name = TEAM_MAP.get(label, "BG")

        cv2.putText(
            image,
            team_name,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1
        )
    return image


def visualize_actual_vs_predicted(image_name, actual_row, pred_row):
    image_path = os.path.join(TEST_IMAGE_FOLDER, image_name)
    
    # Extract the custom analysis fields from the predictions dataframe row
    player_count = pred_row.get('Player Count', 'N/A')
    cluster_info = pred_row.get('Cluster Info', '{}')
    
    # Generate the left side (Actual Ground Truth) - Blue text
    actual_canvas = draw_grid_and_labels(image_path, actual_row, text_color=(255, 0, 0))
    cv2.putText(actual_canvas, "ACTUAL LABELS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Generate the right side (XGBoost Predictions) - Red text
    pred_canvas = draw_grid_and_labels(image_path, pred_row, text_color=(0, 0, 255))
    cv2.putText(pred_canvas, "PREDICTED (XGBoost)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Concatenate the two images horizontally
    side_by_side = np.hstack([actual_canvas, pred_canvas])

    # Display using matplotlib with the updated metadata title layout
    plt.figure(figsize=(16, 9))
    plt.imshow(cv2.cvtColor(side_by_side, cv2.COLOR_BGR2RGB))
    
    # --- DYNAMIC TITLE UPDATE ---
    title_text = f"File: {image_name}   |   Player Count: {player_count}\nCluster Info: {cluster_info}"
    plt.title(title_text, fontsize=12, fontweight='bold', pad=15, loc='center')
    
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"comparison_{image_name.replace('.jpg', '')}.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


if __name__ == "__main__":
    if not os.path.exists(PREDICTIONS_CSV):
        print(f" Error: Predictions file '{PREDICTIONS_CSV}' not found.")
        exit()
        
    if not os.path.exists(ACTUAL_LABELS_CSV):
        print(f"Error: Ground truth master labels file '{ACTUAL_LABELS_CSV}' not found.")
        exit()

    pred_df = pd.read_csv(PREDICTIONS_CSV)
    actual_df = pd.read_csv(ACTUAL_LABELS_CSV)

    print(f"Starting comparison view loop for {len(pred_df)} annotated images...")
    
    for _, pred_row in pred_df.iterrows():
        img_name = pred_row["Image File Name"]
        
        # Look up the matching ground-truth row using the image file name
        matching_actuals = actual_df[actual_df["image"] == img_name]
        
        if matching_actuals.empty:
            print(f"Warning: No ground truth annotations found in labels.csv for {img_name}. Skipping.")
            continue
            
        actual_row = matching_actuals.iloc[0]
        
        # Trigger the visualization layout side-by-side
        visualize_actual_vs_predicted(img_name, actual_row, pred_row)