
import gradio as gr
import pickle
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load label encoder and tokenizer
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load LSTM model
model = keras.models.load_model("lstm_model.keras")
max_len = 128  # Assume max length, adjust if needed

def predict_complaint(text):
    try:
        # Tokenize and pad the input text
        sequences = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequences, maxlen=max_len)
        
        # Predict
        predictions = model.predict(padded, verbose=0)[0]
        predicted_class_idx = predictions.argmax()
        confidence = predictions[predicted_class_idx]
        predicted_label = le.inverse_transform([predicted_class_idx])[0]
        
        # Prepare probabilities dict
        prob_dict = {le.classes_[i]: float(predictions[i]) for i in range(len(le.classes_))}
        
        return predicted_label, round(confidence * 100, 2), prob_dict
    except Exception as e:
        return f"Error: {str(e)}", 0.0, {}

# Create custom theme with nice colors for financial app
theme = gr.themes.Base(
    primary_hue="emerald",
    secondary_hue="sky",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Poppins"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="linear-gradient(135deg, #e0f2fe 0%, #f0fdf4 100%)",
    block_background_fill="#ffffff",
    block_shadow="0 10px 15px -3px rgb(0 0 0 / 0.1)",
    button_primary_background_fill="linear-gradient(90deg, #10b981 0%, #059669 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #059669 0%, #047857 100%)",
)

# Create Gradio app
with gr.Blocks(title="Financial Complaint Classifier", theme=theme) as demo:
    gr.Markdown(
        """
        <div style="text-align: center; margin-bottom: 30px;">
            <h1 style="color: #065f46; font-weight: bold; font-size: 2.5rem;">💼 Financial Complaint Classifier</h1>
            <p style="color: #475569; font-size: 1.125rem;">Enter a financial complaint to classify its category</p>
        </div>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            complaint_input = gr.Textbox(
                label="📝 Enter your financial complaint",
                placeholder="Type your complaint here...",
                lines=8,
                max_lines=15
            )
            classify_btn = gr.Button("🔍 Classify Complaint", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            label_output = gr.Textbox(label="🏷️ Predicted Category", interactive=False)
            confidence_output = gr.Number(label="🎯 Confidence (%)", interactive=False)
            prob_output = gr.Label(label="📊 Probabilities for all categories")
    
    classify_btn.click(
        fn=predict_complaint,
        inputs=complaint_input,
        outputs=[label_output, confidence_output, prob_output]
    )
    
    # Add example complaints
    gr.Examples(
        examples=[
            "I've been charged twice for the same purchase on my credit card",
            "My bank account was closed without any prior notice",
            "I'm being harassed by debt collectors for a loan I never took out"
        ],
        inputs=complaint_input,
        label="📌 Example Complaints"
    )

if __name__ == "__main__":
    demo.launch(share=True, inbrowser=True)
