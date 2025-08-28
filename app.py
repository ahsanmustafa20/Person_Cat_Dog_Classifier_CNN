import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import torch.nn.functional as F

# ======================
# Define Custom CNN
# ======================
class CustomCnnModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(CustomCnnModel, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.con_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.to_linear = self._get_conv_output(self.input_dim)

        self.fc_layer = nn.Sequential(
            nn.Linear(self.to_linear, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, self.num_classes)
        )

    def _get_conv_output(self, input_shape=128):
        with torch.no_grad():
            x = torch.zeros(1, 3, input_shape, input_shape)
            x = self.con_layers(x)
            x = x.view(x.size(0), -1)
            return x.size(1)

    def forward(self, x):
        x = self.con_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x


# ======================
# Streamlit App
# ======================
st.title("Person, Cat and Dog Image Classifier")

# Define class names (change according to your dataset)
class_names = {0: 'Cat', 1: 'Dog', 2: 'Person'}

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CustomCnnModel(input_dim=128, num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
model.eval()

# Define transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# Upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0].cpu().numpy()
        predicted_class = np.argmax(probabilities)
        label = class_names[predicted_class]

    # Show all probabilities
    st.subheader("🔎 Prediction Probabilities")
    for idx, prob in enumerate(probabilities):
        st.write(f"**{class_names[idx]}**: {prob*100:.2f}%")

    # Show final prediction
    st.success(f"✅ Predicted Class: **{label}**")

    # Draw label on image (OpenCV)
    img_cv = np.array(image)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    cv2.putText(img_cv, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (255, 0, 0), 2, cv2.LINE_AA)

    st.image(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB), caption="Prediction Output", use_container_width=True)
