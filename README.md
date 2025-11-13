# 🌼 Flower Recognition using CNN & Transfer Learning (ResNet50)

Production-grade image classification pipeline for recognizing flower species using CNNs and transfer learning (ResNet50). Includes data preprocessing, augmentation, head training, fine-tuning, evaluation, and visualization in a modular, industry-standard way.

## 🚀 Key Features
- ResNet50 backbone (ImageNet-pretrained)
- Two-phase training: head training + fine-tuning
- Clean tf.data pipeline with caching, shuffling, prefetching
- Train / Validation / Test split (70 / 15 / 15)
- Strong, modern data augmentation
- Correct preprocessing using `tf.keras.applications.resnet.preprocess_input`
- Sparse labels with `sparse_categorical_crossentropy`
- Evaluation: accuracy & loss curves, confusion matrix, classification report
- Inference visualizations: predicted vs true labels on raw images
- Production-ready model saving (SavedModel format)

## 📁 Project Structure
```
flowers/
    daisy/
    dandelion/
    rose/
    sunflower/
    tulip/

fixed_flower_resnet_pipeline.py
README.md
```
The dataset must follow a folder-per-class structure.

## 🧠 Approach

1. Dataset Preparation
   - Images gathered from directory structure
   - Split: 70% train, 15% validation, 15% test
   - Labels encoded as integer (sparse)

2. Data Loading
   - Loaded via `tf.data.Dataset`
   - Resized to `224 × 224`
   - Normalized to `float32` (0–1)

3. Data Augmentation
   - Random flip, rotation, zoom, translation
   - Brightness and contrast variations

4. Preprocessing
   - Scale to 0–255 and use:
     `preprocess_input(images * 255.0)`  
   - Matches ImageNet-trained expectations

5. Model Architecture
   - Frozen `ResNet50(include_top=False)` base
   - Head:
     - `GlobalAveragePooling2D`
     - `Dense(256, activation='relu', kernel_regularizer=l2(1e-4))`
     - `Dropout(0.4)`
     - `Dense(num_classes, activation='softmax')`

6. Training Strategy
   - Phase 1: Train new classification head only
   - Phase 2: Unfreeze last ~30 ResNet layers (exclude BatchNorm) and fine-tune with a low learning rate

7. Evaluation
   - Loss & accuracy trends
   - Confusion matrix
   - Per-class precision, recall, F1-score

8. Model Saving
   - Final model saved as:
     `model.save('resnet50_transfer_fixed_savedmodel')`

## 📊 Results
- Validation accuracy (head training)
- Validation accuracy (fine-tuning)
- Final test accuracy
- Confusion matrix and classification report
- Sample inference visualizations (predicted vs true labels on raw images)

## 🔧 Requirements
- tensorflow >= 2.12
- matplotlib
- numpy
- scikit-learn

## ▶️ Running the Script
Run directly:
```
python fixed_flower_resnet_pipeline.py
```
Ensure `DATA_DIR` inside the script points to your dataset directory.

## 🏁 Future Improvements
- Replace ResNet50 with EfficientNetB0/B2
- Add mixed precision training
- Add Grad-CAM visualizations
- Try class-balanced sampling for imbalanced datasets

## 📌 Author
Developed by Vasu Agrawal — AI/ML Engineer & Deep Learning Practitioner  
GitHub: https://github.com/vasuag09  
LinkedIn: https://www.linkedin.com/in/vasu-agrawal20/
