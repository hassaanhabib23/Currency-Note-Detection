import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
import cv2
import collections




# -------------------------------
# Classes (manual list in training order)
# -------------------------------
class_names = [
    '1000_back', '1000_front',
    '100_back', '100_front',
    '10_back', '10_front',
    '20_back', '20_front',
    '5000_back', '5000_front',
    '500_back', '500_front',
    '50_back', '50_front'
]

# -------------------------------
# Load Model
# -------------------------------
num_classes = len(class_names)
model = models.resnet50(weights="IMAGENET1K_V1")
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)
model.load_state_dict(torch.load("currency_model_state (1).pth", map_location="cpu"))
model.eval()

# -------------------------------
# Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------------
# Prediction Function
# -------------------------------
def predict_frame(frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
    return class_names[pred.item()], conf.item()

def note_label(pred_class):
    if pred_class in ["10_front", "10_back"]:
        return "10 Rupees Note"
    elif pred_class in ["20_front", "20_back"]:
        return "20 Rupees Note"
    elif pred_class in ["50_front", "50_back"]:
        return "50 Rupees Note"
    elif pred_class in ["100_front", "100_back"]:
        return "100 Rupees Note"
    elif pred_class in ["500_front", "500_back"]:
        return "500 Rupees Note"
    elif pred_class in ["1000_front", "1000_back"]:
        return "1000 Rupees Note"
    elif pred_class in ["5000_front", "5000_back"]:
        return "5000 Rupees Note"
    else:
        return "Unknown"

# -------------------------------
# Camera Loop with Smoothed Predictions
# -------------------------------
cap = cv2.VideoCapture(0)

predicted_text = "No note detected"
last_preds = collections.deque(maxlen=5)  # keep last 5 predictions

CONF_THRESHOLD = 0.70

while True:
    ret, frame = cap.read()
    if not ret:
        break

    pred_class, conf = predict_frame(frame)

    if conf > CONF_THRESHOLD:
        last_preds.append(note_label(pred_class))
    else:
        last_preds.append("No note detected")

    # Majority vote from last 5 frames
    if last_preds:
        predicted_text = max(set(last_preds), key=last_preds.count)

    # Show result
    cv2.putText(frame, predicted_text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Currency Detection", frame)
    print(frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
