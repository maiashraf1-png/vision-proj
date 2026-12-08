import json
import streamlit as st
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️", layout="wide")

BIN = {
    "battery": ("🔋 Hazardous Waste", "Take to a battery collection point. Never put in regular trash."),
    "biological": ("🍃 Organic / Compost", "Food and plant waste. Use the compost bin."),
    "brown-glass": ("🟤 Glass Bin", "Rinse and place in the glass recycling bin."),
    "green-glass": ("🟢 Glass Bin", "Rinse and place in the glass recycling bin."),
    "white-glass": ("⚪ Glass Bin", "Rinse and place in the glass recycling bin."),
    "cardboard": ("📦 Paper & Cardboard Bin", "Flatten boxes before recycling. Keep dry."),
    "paper": ("📄 Paper & Cardboard Bin", "Clean, dry paper only."),
    "plastic": ("🧴 Plastic Bin", "Empty and rinse containers."),
    "metal": ("🥫 Metal Bin", "Cans and metal items. Rinse first."),
    "clothes": ("👕 Textile Donation", "Donate or use a textile collection container."),
    "shoes": ("👟 Textile / Donation", "Donate if usable, otherwise textile collection."),
    "trash": ("🗑️ General Waste", "Non-recyclable items."),
}

@st.cache_resource
def load_model():
    classes = json.load(open("class_names.json"))
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, len(classes)))
    m.load_state_dict(torch.load("waste_model.pth", map_location="cpu"))
    m.eval()
    return m, classes

model, classes = load_model()
tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.title("♻️ Smart Waste Classification")
st.caption("CNN-based recycling assistant (MobileNetV2 Transfer Learning, 12 classes)")

with st.sidebar:
    st.header("About")
    st.write("Upload a photo of a waste item and the model tells you its category and which bin to use.")
    st.write("**Classes:** " + ", ".join(classes))
    mode = st.radio("Input", ["Upload image", "Use camera"])

file = st.file_uploader("Upload", type=["jpg", "jpeg", "png"]) if mode == "Upload image" else st.camera_input("Take a photo")

if file:
    img = Image.open(file).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0]
    top = torch.topk(probs, 3)
    c1, c2 = st.columns(2)
    with c1:
        st.image(img, use_container_width=True)
    with c2:
        best = classes[top.indices[0]]
        st.subheader(f"Prediction: {best}")
        st.metric("Confidence", f"{top.values[0]*100:.1f}%")
        bin_name, tip = BIN[best]
        st.success(f"**{bin_name}**")
        st.info(tip)
        st.write("**Top 3**")
        for p, i in zip(top.values, top.indices):
            st.progress(float(p), text=f"{classes[i]}: {p*100:.1f}%")