import os
import cv2
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
import warnings

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression  # Added Logistic Regression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from collections import Counter
from skimage.feature import local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from create_dataset import split_into_grid, extract_features
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# Assuming these are imported from your local setup
# from create_dataset import split_into_grid, extract_features

# ============================================================
# CONFIG
# ============================================================
IMAGE_SIZE = (800, 600)
GRID_ROWS = 8
GRID_COLS = 8
CELL_WIDTH = 100
CELL_HEIGHT = 75
NUM_CLASSES = 11

TRAIN_IMAGE_FOLDER = "../Create Labels/static/dataset"
LABEL_CSV = "../Create Labels/outputs/labels.csv"

# Model paths
MODEL_PATH_SVM = "model_group_13_svm.pkl"
MODEL_PATH_LR = "model_group_13_lr.pkl"    # Path for Logistic Regression
MODEL_PATH_XGB = "model_group_13_xgb.pkl"
MODEL_PATH_RF = "model_group_13_rf.pkl"
MODEL_PATH_LGBM = "model_group_13_lgbm.pkl"

TEAM_MAP = {
    0: "BG", 1: "CSK", 2: "DC", 3: "GT", 4: "KKR",
    5: "LSG", 6: "MI", 7: "PBKS", 8: "RR", 9: "RCB", 10: "SRH"
}

# ============================================================
# INFERENCE
# ============================================================

# Modifying function signature to accept the loaded model object instead of a string path
def predict_image(loaded_model_dict, image_path):
    image = cv2.imread(image_path)
    if image is None:
        return [0] * 64
        
    image = cv2.resize(image, IMAGE_SIZE)
    cells = split_into_grid(image)

    predictions = []
    model = loaded_model_dict['model']
    label_encoder = loaded_model_dict.get('label_encoder', None)

    for cell in cells:
        features = extract_features(cell)
        features = features.reshape(1, -1)
        
        if label_encoder is not None:  # XGBoost path using pre-loaded encoder
            xgb_raw_preds = model.predict(features)
            pred = label_encoder.inverse_transform(xgb_raw_preds.astype(int))[0]
        else:                          # SVM, RF, LR paths
            pred = model.predict(features)[0]

        predictions.append(pred)

    return predictions

# ============================================================
# GENERATE CSV OUTPUT
# ============================================================

def generate_predictions_csv(model_path,image_folder, output_csv):
    print(f"Generating predictions for images in {image_folder} using model {model_path}...")
    
    # --------------------------------------------------------
    # CRITICAL FIX: Load the pickle artifact ONCE right here!
    # --------------------------------------------------------
    if not os.path.exists(model_path):
        print(f" Model path not found: {model_path}. Skipping.")
        return

    with open(model_path, "rb") as f:
        raw_artifact = pickle.load(f)
        
    # Standardize structure into an operational dictionary
    if model_path == MODEL_PATH_XGB or model_path == MODEL_PATH_LGBM:
        loaded_model_dict = {
            'model': raw_artifact['pipeline'],
            'label_encoder': raw_artifact['label_encoder']
        }
    else:
        loaded_model_dict = {
            'model': raw_artifact,
            'label_encoder': None
        }

    rows = []
    test_annotations= pd.read_csv('test_data.csv')
    test_annotations['Train Or Test'] = 'test'
    
    train_annotations = pd.read_csv('train_data.csv')
    train_annotations['Train Or Test'] = 'train'
    combined_annotations = pd.concat([train_annotations, test_annotations], ignore_index=True)
    
    image_files = combined_annotations['image'].tolist()
    for image_name in image_files:
        image_path = os.path.join(image_folder, image_name)
        
        # Pass the pre-loaded dictionary instead of the filename string
        preds = predict_image(loaded_model_dict, image_path)

        row = {
            "Image File Name": image_name,
            
        }
        row.update({'Train Or Test': combined_annotations[combined_annotations['image'] == image_name]['Train Or Test'].values[0]})
        for i in range(64):
            row[f"c{i+1}"] = int(preds[i])
        

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(f"{model_path}_{output_csv}".replace(".pkl",""), index=False)
    print(f" Saved predictions completely to {model_path}_{output_csv}")


def count_players_in_huddle(grid_predictions, avg_player_cells=4):
    G = nx.Graph()
    rows, cols = grid_predictions.shape
    
    for r in range(rows):
        for c in range(cols):
            if grid_predictions[r, c] > 0:
                G.add_node((r, c), team=grid_predictions[r, c])
                
    for (r, c) in G.nodes():
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                
                if (nr, nc) in G.nodes():
                    if G.nodes[(r, c)]['team'] == G.nodes[(nr, nc)]['team']:
                        G.add_edge((r, c), (nr, nc))
                        
    total_players = 0
    subgraphs = list(nx.connected_components(G))
    cluster_info = {}
    
    for cluster in subgraphs:
        cluster_players = 0
        cluster_size = len(cluster)
        
        r_coords = [node[0] for node in cluster]
        c_coords = [node[1] for node in cluster]
        cluster_id = int(grid_predictions[r_coords[0], c_coords[0]])
        width = max(c_coords) - min(c_coords) + 1
        height = max(r_coords) - min(r_coords) + 1
        
        if cluster_size > avg_player_cells and (width >= height or width >= avg_player_cells):
            estimated_players = int(np.round(cluster_size / avg_player_cells))
            total_players += max(1, estimated_players)
            cluster_players += max(1, estimated_players)
        elif cluster_size == 1 or height == 1:
            total_players += 0
            cluster_players += 0
        else:
            total_players += 1
            cluster_players += 1
            
        if cluster_players > 0:
            if cluster_id in cluster_info:
                cluster_info[cluster_id] += cluster_players
            else:
                cluster_info[cluster_id] = cluster_players
                
    return total_players, cluster_info



def plot_multiclass_roc_auc(clf_name, clf_pipeline, X_eval, y_eval, label_encoder=None):
    """
    Computes One-vs-Rest ROC curves and AUC scores for an 11-class prediction matrix.
    Handles probability vs. decision function routing across models dynamically.
    """
    # 1. Binarize the true labels into a one-hot representation for the 11 classes
    classes = np.arange(NUM_CLASSES)
    y_eval_bin = label_binarize(y_eval, classes=classes)
    
    # 2. Get continuous prediction confidence scores dynamically based on model capabilities
    classifier = clf_pipeline.named_steps['classifier']
    
    if hasattr(classifier, "predict_proba"):
        # XGBoost, Random Forest, Logistic Regression, and calibrated SVMs
        y_score = clf_pipeline.predict_proba(X_eval)
    elif hasattr(classifier, "decision_function"):
        # Default uncalibrated Support Vector Machines
        y_score = clf_pipeline.decision_function(X_eval)
    else:
        print(f"⚠️ Model {clf_name.upper()} does not support scoring thresholds. Skipping ROC calculation.")
        return

    # 3. Compute ROC curve metrics per class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(NUM_CLASSES):
        fpr[i], tpr[i], _ = roc_curve(y_eval_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    # 4. Generate the Visualization Layout
    plt.figure(figsize=(10, 8))
    
    # Plot distinct lines for each of your 11 classes
    for i in range(NUM_CLASSES):
        team_name = TEAM_MAP.get(i, f"Class {i}")
        plt.plot(
            fpr[i], tpr[i], 
            label=f'ROC curve of class {team_name} (area = {roc_auc[i]:.2f})',
            lw=1.5
        )
        
    # Plot baseline random-guess line
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title(f'Receiver Operating Characteristic (ROC) - {clf_name.upper()}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(axis='both', alpha=0.3)
    
    # Save chart asset cleanly to disk before rendering
    output_img_path = f"roc_auc_{clf_name.lower()}.png"
    plt.savefig(output_img_path, dpi=300, bbox_inches='tight')
    print(f"Saved ROC AUC chart asset completely to {output_img_path}")
    plt.show()
    plt.close()


# ============================================================
# TRAIN MODEL
# ============================================================
def train_model():
    # Load your extracted hand-crafted features
    train_data = np.load("ipl_features_train_resampled.npz")
    X_train= train_data["X"]
    y_train = train_data["y"]
    test_data = np.load("ipl_features_test.npz")
    X_test = test_data["X"]
    y_test = test_data["y"]

    print(f"Original feature dimension: {X_train.shape[1]}\n")

    # ============================================================
    # CLASSIFIER DEFINITIONS WITH ARCHITECTURAL FLAGS
    # ============================================================
    classifiers = {
    'svm': {
        'model': SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced'),
        'model_path': MODEL_PATH_SVM,
        'requires_encoding': False,
        'requires_pca': True       # Distance-based (RBF kernel) -> Benefits from PCA
    },
    'logistic_regression': {
        'model': LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42),
        'model_path': MODEL_PATH_LR,
        'requires_encoding': False,
        'requires_pca': True       # Linear/Gradient-based -> Benefits from PCA
    }
    ,
    'xgb': {
            'model': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                   use_label_encoder=False, eval_metric='mlogloss', verbosity=0)

                ,
            'model_path': MODEL_PATH_XGB,
            'requires_encoding': True,
            'requires_pca': False      # Tree-based -> Safe to skip PCA
        },
        # 'lgbm': {
        #     'model': LGBMClassifier(n_estimators=600, max_depth=-1, learning_rate=0.05,
        #                             class_weight='balanced', random_state=42),
        #     'model_path': MODEL_PATH_LGBM,
        #     'requires_encoding': True,
        #     'requires_pca': False      # Tree-based -> Safe to skip PCA
        # },


        
        
    
    'rf': {
        'model': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42,
                                        class_weight='balanced', n_jobs=-1),
        'model_path': MODEL_PATH_RF,
        'requires_encoding': False,
        'requires_pca': False      # Tree-based -> Safe to skip PCA
    }
    }

    # ============================================================
    # TRAIN ALL CLASSIFIERS IN A LOOP
    # ============================================================
    for clf_name, clf_config in classifiers.items():
        print("=" * 60)
        print(f"Training {clf_name.upper()} Pipeline...")
        print("=" * 60)

        # 1. Dynamically assemble the scikit-learn pipeline steps
        pipeline_steps = [('scaler', StandardScaler())]
        
        if clf_config['requires_pca']:
            print(f"Adding PCA (90% variance) to {clf_name.upper()} pipeline architecture...")
            #print total number of features before PCA
            print(f"{clf_name.upper()} - feature dimension before PCA: {X_train.shape[1]}")
            pipeline_steps.append(('pca', PCA(n_components=0.90, random_state=42)))
        else:
            print(f"Skipping PCA for {clf_name.upper()} (retaining raw scale-invariant feature space)...")
            
        pipeline_steps.append(('classifier', clf_config['model']))
        
        # Instantiate the final unified pipeline object
        clf_pipeline = Pipeline(pipeline_steps)

        # 2. Target label encoding adjustments for XGBoost
        if clf_config['requires_encoding']:
            label_encoder = LabelEncoder()
            y_train_fit = label_encoder.fit_transform(y_train)
            y_test_eval = label_encoder.transform(y_test)
        else:
            y_train_fit = y_train
            y_test_eval = y_test

        # 3. Fit the complete operational pipeline
        clf_pipeline.fit(X_train, y_train_fit)
        
        #print total number of features after PCA (if applied) 
        if clf_config['requires_pca']:
            pca_step = clf_pipeline.named_steps['pca']
            print(f"{clf_name.upper()} - PCA reduced feature dimension to: {pca_step.n_components_}\n")
        # 4. Generate evaluation predictions
        y_pred_raw = clf_pipeline.predict(X_test)
        y_pred_train_raw = clf_pipeline.predict(X_train)
        
        if clf_config['requires_encoding']:
            y_pred = label_encoder.inverse_transform(y_pred_raw.astype(int))
            y_pred_train = label_encoder.inverse_transform(y_pred_train_raw.astype(int))
        else:
            y_pred = y_pred_raw
            y_pred_train = y_pred_train_raw

        # 5. Display evaluation validation charts for both train and test sets
        print(f"\nEvaluating {clf_name.upper()}...")
        print(f"{clf_name.upper()} Classification Report test:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        print(f"{clf_name.upper()} Classification Report train:")
        print(classification_report(y_train, y_pred_train, zero_division=0))
        
        # --------------------------------------------------------
        # NEW ADDITION: Generate and save ROC AUC plots for Test data
        # --------------------------------------------------------
        encoder_to_pass = label_encoder if clf_config['requires_encoding'] else None
        
        # XGBoost requires target labels to match the encoded domain space [0-10]
        y_test_roc_input = y_test_eval if clf_config['requires_encoding'] else y_test
        
        plot_multiclass_roc_auc(clf_name, clf_pipeline, X_test, y_test_roc_input, encoder_to_pass)

        # 6. Save the comprehensive operational pipeline artifact
        if clf_config['requires_encoding']:
            artifact = {'pipeline': clf_pipeline, 'label_encoder': label_encoder}
        else:
            artifact = clf_pipeline

        with open(clf_config['model_path'], "wb") as f:
            pickle.dump(artifact, f)
        print(f"{clf_name.upper()} integrated pipeline saved to {clf_config['model_path']}\n")

if __name__ == "__main__":
    train_model()
    print("\n" + "=" * 60)
    print("All models trained, selectively optimized with PCA, and exported successfully!")
    print("=" * 60)
    # Clean up standard parallel warnings streams safely if any lingering systems remain
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    
    models = [MODEL_PATH_XGB]
    
    for model_path in models:
        # Check if model exists before running pipeline steps
        if not os.path.exists(model_path):
            continue
            
        generate_predictions_csv(model_path, "../Create Labels/static/dataset", "predictions.csv")
        print("=" * 40)
        output_csv = "predictions.csv"
        predictions_path = Path(__file__).with_name(f"{model_path}_{output_csv}".replace(".pkl",""))
        if not predictions_path.exists():
            continue
            
        pred_df = pd.read_csv(predictions_path)
        # 1. Initialize lists to collect the new column data
        player_counts_list = []
        cluster_info_list = []
        
        for _, row in pred_df.iterrows():
            grid_values = row.filter(regex=r"^c\d+$").astype(int).to_numpy().reshape(8, 8)
            grid_predictions = np.asarray(grid_values, dtype=int).reshape(8, 8)
            player_count, cluster_info = count_players_in_huddle(grid_predictions)

            cluster_info = {TEAM_MAP[key]: value for key, value in cluster_info.items()}
            
            # 2. Append the calculated metrics to our tracking lists
            player_counts_list.append(player_count)
            cluster_info_list.append(str(cluster_info))
        
        # 3. Assign the full lists to the DataFrame columns simultaneously
        pred_df['Player Count'] = player_counts_list
        pred_df['Cluster Info'] = cluster_info_list
        
        # 4. Save the updated DataFrame back to the CSV
        pred_df.to_csv(predictions_path, index=False)
        print(f"Updated {predictions_path} with player count and cluster info.\n")
        
            
