import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image, UnidentifiedImageError
import pandas as pd

# -----------------------------
# Step 1: Page configuration
# -----------------------------
st.set_page_config(
    page_title="Image Classification with PyTorch & Streamlit",
    page_icon="🔍",
    layout="centered"
)

st.title("Simple Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit (CPU-only)")

# -----------------------------
# Step 3: Configure CPU-only device
# -----------------------------
DEVICE = torch.device("cpu")

# -----------------------------
# Step 4 & Step 5: Load pretrained ResNet-18, transforms, and labels
# -----------------------------
@st.cache_resource
def load_model_and_transforms():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()

    preprocess = weights.transforms()
    labels = weights.meta["categories"]
    return model, preprocess, labels


model, preprocess, labels = load_model_and_transforms()

# -----------------------------
# Step 6: File uploader UI (JPG/PNG)
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image (jpg/png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read this image: {exc}")
        st.stop()

    # Display uploaded image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # -----------------------------
    # Step 7: Convert image to tensor & perform CPU inference without gradients
    # -----------------------------
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(DEVICE)  # shape: [1, 3, 224, 224]

    with torch.no_grad():
        outputs = model(input_batch)
        # -----------------------------
        # Step 8: Apply Softmax & get Top-5 predictions
        # -----------------------------
        probabilities = F.softmax(outputs[0], dim=0)

    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{i + 1}. {labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i].item():.4f} ({top5_prob[i].item() * 100:.2f}%)"
        )

    # Build Pandas DataFrame for table and chart
    df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid.tolist()],
        "Probability": [float(p) for p in top5_prob.tolist()]
    })

    st.write("### 📊 Predictions Table")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # -----------------------------
    # Step 9: Visualize prediction probabilities using a bar chart
    # -----------------------------
    st.write("### 📈 Prediction Probabilities")
    st.bar_chart(df.set_index("Label")["Probability"])

else:
    st.info("👆 Please upload an image to start.")