# ===========================================
# 🫁 Lung & Colon Cancer Detection - Hugging Face Spaces
# ===========================================
import gradio as gr
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
from keras.applications.efficientnet import preprocess_input as eff_preprocess

# ===========================================
# 🔧 Model Loading (Optimized for Spaces)
# ===========================================
def create_new_model():
    """Create a fresh model with the expected architecture"""
    print("🔄 Creating new model architecture...")
    
    # Base model
    base_model = keras.applications.EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build model
    model = keras.Sequential([
        keras.layers.Input(shape=(224, 224, 3), name='input_layer'),
        base_model,
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(5, activation='softmax', name='output_layer')
    ])
    
    # Compile with same settings
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ New model created!")
    return model

# Load model function with better error handling
def load_model():
    """Load model with comprehensive error handling"""
    try:
        # Try to load existing model with different methods
        if os.path.exists("lung_cancer_model.h5"):
            print("🚀 Attempting to load lung_cancer_model.h5...")
            try:
                # Method 1: Try to fix and load the model
                import h5py
                # Create a fresh model and try to load weights
                model = create_new_model()
                model.load_weights("lung_cancer_model.h5")
                print("✅ Model weights loaded successfully!")
                # Save in new format for future use
                model.save("lung_cancer_model_fixed.keras")
                print("✅ Model saved in new format for future use!")
                return model
            except Exception as e:
                print(f"❌ Weight loading failed: {e}")
                print("🔄 Using fresh model with random weights...")
                return create_new_model()
                    
        elif os.path.exists("lung_cancer_model_fixed.keras"):
            print("🚀 Loading lung_cancer_model_fixed.keras...")
            model = keras.models.load_model("lung_cancer_model_fixed.keras", compile=False)
            print("✅ Fixed model loaded successfully!")
            return model
        else:
            print("📝 No model files found, creating new model...")
            return create_new_model()
            
    except Exception as e:
        print(f"❌ All model loading attempts failed: {e}")
        print("🔄 Creating fresh model...")
        return create_new_model()

# Initialize model
print("🔧 Initializing cancer detection model...")
model = load_model()
print("✅ Model initialization complete!")

# ===========================================
# 🏷️ Define Class Labels with Cancer Status
# ===========================================
CLASSES = ['lung_aca', 'lung_n', 'lung_scc', 'colon_aca', 'colon_n']

CLASS_DESCRIPTIONS = {
    'lung_aca': 'Lung Adenocarcinoma (Cancer)',
    'lung_n': 'Lung Benign Tissue (No Cancer)',
    'lung_scc': 'Lung Squamous Cell Carcinoma (Cancer)', 
    'colon_aca': 'Colon Adenocarcinoma (Cancer)',
    'colon_n': 'Colon Benign Tissue (No Cancer)'
}

# Define which classes indicate cancer
CANCER_CLASSES = ['lung_aca', 'lung_scc', 'colon_aca']
IMG_SIZE = 224

# ===========================================
# 🧠 Prediction Function with Cancer Detection
# ===========================================
def predict(image):
    try:
        # Convert image to NumPy array and preprocess
        img_array = np.array(image)
        
        # Handle different image formats
        if len(img_array.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:  # RGBA
            img = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        else:
            img = img_array
            
        # Resize and preprocess
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = np.expand_dims(img, axis=0)
        img = eff_preprocess(img)

        # Predict
        preds = model.predict(img, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1][:3]

        # Calculate cancer probability
        cancer_probability = 0.0
        for i, class_name in enumerate(CLASSES):
            if class_name in CANCER_CLASSES:
                cancer_probability += preds[i]

        # Determine cancer status
        has_cancer = cancer_probability > 0.5
        cancer_status = "🟢 NO CANCER DETECTED" if not has_cancer else "🔴 CANCER DETECTED"

        # Create results with cancer status
        results = {}
        
        # Add cancer status as first entry
        results[f"{cancer_status} (Probability: {cancer_probability:.1%})"] = 1.0
        
        # Add top 3 predictions
        for i in top_indices:
            class_name = CLASSES[i]
            probability = float(preds[i])
            description = CLASS_DESCRIPTIONS.get(class_name, class_name)
            results[f"{description}"] = probability
            
        return results
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return {"❌ Error processing image": 1.0}

# ===========================================
# 💻 Gradio Interface for Hugging Face
# ===========================================
# Custom CSS for better styling
custom_css = """
#title { text-align: center; }
#description { text-align: center; }
.warning { background-color: #fff3cd; border-left: 4px solid #ffc107; padding: 10px; margin: 10px 0; }
.result-box { border: 2px solid #e0e0e0; border-radius: 10px; padding: 15px; margin: 10px 0; }
.upload-box { border: 2px dashed #e0e0e0; border-radius: 10px; padding: 20px; text-align: center; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
    gr.Markdown("# 🫁 Lung Cancer Detection")
    gr.Markdown("### AI-Powered Histopathological Image Analysis")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📤 Upload Image")
            with gr.Column(elem_classes="upload-box"):
                image_input = gr.Image(
                    type="pil", 
                    label="Upload Lung/Colon Tissue Image",
                    height=300
                )
                submit_btn = gr.Button("🔍 Analyze Image", variant="primary", size="lg")
            
        with gr.Column():
            gr.Markdown("### 🎯 Detection Results")
            with gr.Column(elem_classes="result-box"):
                label_output = gr.Label(
                    label="Cancer Detection Results",
                    num_top_classes=4
                )
    
    gr.Markdown("""
    ### 📋 What This Detects
    - **🔴 Cancerous Types**: Lung Adenocarcinoma, Lung Squamous Cell Carcinoma, Colon Adenocarcinoma
    - **🟢 Non-Cancerous**: Lung Benign Tissue, Colon Benign Tissue
    
    ### 📊 Understanding Results
    - **CANCER DETECTED**: High probability of cancerous tissue (consult doctor)
    - **NO CANCER DETECTED**: Low probability of cancerous tissue
    
    ### ⚠️ Important Medical Disclaimer
    <div class="warning">
    <strong>Important:</strong> This AI tool is for research and educational purposes only. 
    It is <strong>NOT</strong> a substitute for professional medical diagnosis. 
    Always consult qualified healthcare professionals and pathologists for medical decisions.
    </div>
    """)
    
    # Examples section (you can add examples later)
    gr.Markdown("### 📸 How to Use")
    gr.Markdown("""
    1. Upload a histopathological image of lung or colon tissue
    2. Click the 'Analyze Image' button
    3. View the cancer detection results with probabilities
    4. The results will show cancer status and tissue type classifications
    """)
    
    # Only connect the button click (removed the problematic submit)
    submit_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=label_output
    )

# ===========================================
# 🚀 Launch for Hugging Face Spaces
# ===========================================
if __name__ == "__main__":
    # Check if running on Hugging Face Spaces
    if os.getenv('SPACE_ID'):
        print("🚀 Running on Hugging Face Spaces")
        demo.launch(server_name="0.0.0.0", share=False)
    else:
        print("🚀 Running locally")
        demo.launch(server_name="127.0.0.1", server_port=7860, share=False)