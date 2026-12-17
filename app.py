import gradio as gr, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Change this to your Hugging Face model id after uploading the model
MODEL = "YOUR_HF_USERNAME/fake-news-xlmr"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()

def classify(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0].numpy()
    return {"Fake": float(probs[0]), "Real": float(probs[1])}

gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=6, label="News text (English / Tamil)"),
    outputs=gr.Label(num_top_classes=2),
    title="Fake News Detection (research demo)",
    description="Warning: this model scored 99.9% on its own dataset but 50% on style-swapped tests. It reacts to writing style, not to whether a claim is true. Do not use it to judge real news.",
    examples=[["The Ministry of Health announced on Monday that drinking hot water cures diabetes, a spokesperson told reporters."],
              ["SHOCKING!!! All mobile phones will be banned from tomorrow, share now!!!"]],
).launch()