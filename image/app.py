import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms

# ==============================
# Config
# ==============================
WEIGHTS_PATH = "model_weights.pth"
IMG_SIZE     = 224
NUM_CLASSES  = 64
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


CLASS_NAMES = [
    "antelope", "badger", "bat", "bear", "bee", "beetle", "bison", "boar",
    "butterfly", "cat", "caterpillar", "chimpanzee", "cockroach", "cow", "coyote",
    "crab", "crow", "deer", "dog", "dolphin", "donkey", "dragonfly", "duck",
    "eagle", "elephant", "flamingo", "fly", "fox", "goat", "goldfish", "goose",
    "gorilla", "grasshopper", "hamster", "hare", "hedgehog", "hippopotamus",
    "hornbill", "horse", "hummingbird", "hyena", "jellyfish", "kangaroo",
    "koala", "ladybugs", "leopard", "lion", "lizard", "lobster", "mosquito",
    "moth", "mouse", "octopus", "okapi", "orangutan", "otter", "owl", "ox",
    "oyster", "panda", "parrot", "pelican", "penguin", "pig", "pigeon",
    "porcupine",
]

# ==============================
# Model Definition
# ==============================
class CNNBlock(nn.Module):
    def __init__(self, params: dict):
        super(CNNBlock, self).__init__()
        self.conv1   = nn.Conv2d(params['n_inp_channels'], params['n_hidden_channels'],
                                 kernel_size=(3,3), stride=(1,1), padding=(1,1), bias=False)
        self.bn1     = nn.BatchNorm2d(params['n_hidden_channels'])
        self.act1    = nn.ELU(1.2)
        self.conv2   = nn.Conv2d(params['n_hidden_channels'], params['n_out_channels'],
                                 kernel_size=(3,3), stride=(1,1), padding=(1,1), bias=False)
        self.bn2     = nn.BatchNorm2d(params['n_out_channels'])
        self.act2    = nn.ELU(1.2)
        self.pooling = params['pooling']
        self.dropout = nn.Dropout(params['dropout_rate'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.dropout(self.pooling(x))
        return x


class CNNModel(nn.Module):
    def __init__(self, num_classes: int = 64):
        super(CNNModel, self).__init__()

        def block(ic, hc, oc, dr, pool):
            return CNNBlock({'n_inp_channels': ic, 'n_hidden_channels': hc,
                             'n_out_channels': oc, 'dropout_rate': dr, 'pooling': pool})

        mp = nn.MaxPool2d((2,2), (2,2), (0,0))
        self._block_1 = block(3,   16,  32,  0.23, mp)
        self._block_2 = block(32,  32,  64,  0.20, mp)
        self._block_3 = block(64,  64,  128, 0.30, mp)
        self._block_4 = block(128, 128, 256, 0.32, mp)
        self._block_5 = block(256, 256, 512, 0.38, nn.AdaptiveAvgPool2d((1,1)))

        self._dnn_clf = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256), nn.ELU(1.2),
            nn.Linear(256, 128, bias=False), nn.BatchNorm1d(128), nn.ELU(1.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._block_5(self._block_4(self._block_3(self._block_2(self._block_1(x)))))
        return self._dnn_clf(x)


model = CNNModel(num_classes=NUM_CLASSES)
state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.eval()
model.to(DEVICE)

# ==============================
# Preprocessing
# ==============================
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ==============================
# Prediction — called ONCE on the original image only
# ==============================
def predict(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor  = preprocess(img_rgb).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        idx   = torch.argmax(probs).item()
        conf  = probs[0][idx].item()
    label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
    return label, conf

# ==============================
# 5 Filters
# ==============================
def apply_filters(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # RGB to Grayscale conversion (already have this, but keeping it explicit)
    grayscale = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    
    # High Contrast (increase contrast using histogram equalization or alpha scaling)
    # Method 1: Using CLAHE (Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    high_contrast_gray = clahe.apply(gray)
    high_contrast = cv2.cvtColor(high_contrast_gray, cv2.COLOR_GRAY2RGB)
    
    # Alternative high contrast method (alpha scaling)
    # high_contrast_rgb = cv2.convertScaleAbs(img_bgr, alpha=1.5, beta=0)
    
    # Low Contrast (reduce contrast using alpha scaling)
    low_contrast = cv2.convertScaleAbs(img_bgr, alpha=0.5, beta=0)
    low_contrast_rgb = cv2.cvtColor(low_contrast, cv2.COLOR_BGR2RGB)
    
    # Order Statistics Filter (using median as example)
    order_stats = cv2.medianBlur(gray, 3)
    order_stats_rgb = cv2.cvtColor(order_stats, cv2.COLOR_GRAY2RGB)
    
    # Average Filter
    avg_filter = cv2.blur(img_bgr, (5,5))
    avg_filter_rgb = cv2.cvtColor(avg_filter, cv2.COLOR_BGR2RGB)
    
    # Laplacian Filter (edge detection)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F)).astype(np.uint8)
    laplacian_rgb = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)
    
    # Median Filter
    median_filter = cv2.medianBlur(img_bgr, 5)
    median_filter_rgb = cv2.cvtColor(median_filter, cv2.COLOR_BGR2RGB)
    
    return {
        "Original (Reference)": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "RGB to Grayscale": grayscale,
        "High Contrast": high_contrast,
        "Low Contrast": low_contrast_rgb,
        "Order Statistics Filter": order_stats_rgb,
        "Average Filter": avg_filter_rgb,
        "Laplacian Filter": laplacian_rgb,
        "Median Filter": median_filter_rgb,
    }

# ==============================
# UI constants
# ==============================
THUMB   = 260
PAD_X   = 30
PAD_Y   = 20
COLS    = 4
LABEL_H = 26
PRED_H  = 22
BG      = "#1e1e2e"
FG      = "#cdd6f4"
ACCENT  = "#89b4fa"
GREEN   = "#a6e3a1"

root = tk.Tk()
root.title("Animal Classifier")
root.geometry("1200x860")
root.configure(bg=BG)

# Header
header = tk.Frame(root, bg=BG)
header.pack(fill=tk.X, padx=20, pady=(12, 4))
tk.Label(header, text="Animal Classifier", font=("Helvetica", 20, "bold"),
         fg=FG, bg=BG).pack(side=tk.LEFT)
tk.Button(header, text="Upload Image", command=lambda: upload_image(),
          font=("Helvetica", 13), bg=ACCENT, fg=BG,
          relief=tk.FLAT, padx=16, pady=6, cursor="hand2").pack(side=tk.RIGHT)

# Prediction banner
pred_banner = tk.Label(root, text="Upload an image to classify it.",
                       font=("Helvetica", 13), fg=GREEN, bg=BG)
pred_banner.pack(pady=(0, 6))

# Scrollable canvas
cf = tk.Frame(root, bg=BG)
cf.pack(fill=tk.BOTH, expand=True)
sb = tk.Scrollbar(cf, orient=tk.VERTICAL)
sb.pack(side=tk.RIGHT, fill=tk.Y)
canvas = tk.Canvas(cf, bg=BG, highlightthickness=0, yscrollcommand=sb.set)
canvas.pack(fill=tk.BOTH, expand=True)
sb.config(command=canvas.yview)

# ==============================
# Display — no double-conversion, prediction on original only
# ==============================
def display_images(original_bgr, class_name, confidence, filtered_images):
    canvas.delete("all")
    
    # Create entries list with all filtered images
    entries = []
    for title, img_rgb in filtered_images.items():
        entries.append((title, img_rgb))
    
    row_h = THUMB + LABEL_H + PRED_H + PAD_Y * 2
    tk_images = []
    
    # Display prediction banner on the first image (original)
    for i, (title, img_rgb) in enumerate(entries):
        row, col = divmod(i, COLS)
        x = col * (THUMB + PAD_X) + PAD_X
        y = row * row_h + PAD_Y + LABEL_H
        
        tk_img = ImageTk.PhotoImage(Image.fromarray(cv2.resize(img_rgb, (THUMB, THUMB))))
        tk_images.append(tk_img)
        
        canvas.create_text(x + THUMB // 2, y - LABEL_H // 2,
                          text=title, font=("Helvetica", 11, "bold"), fill=FG)
        canvas.create_image(x, y, anchor=tk.NW, image=tk_img)
        
        # Show prediction only on the original image
        if title == "Original (Reference)":
            canvas.create_text(x + THUMB // 2, y + THUMB + PRED_H // 2,
                              text=f"Predicted: {class_name}  ({confidence:.1%})",
                              font=("Helvetica", 10, "bold"), fill=GREEN)
    
    canvas.images = tk_images
    total_rows = (len(entries) + COLS - 1) // COLS
    canvas.configure(scrollregion=(0, 0, COLS * (THUMB + PAD_X) + PAD_X,
                                   total_rows * row_h + PAD_Y))

# ==============================
# Upload handler
# ==============================
def upload_image():
    path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    if not path:
        return
    img = cv2.imread(path)
    if img is None:
        messagebox.showerror("Error", f"Could not read image:\n{path}")
        return
    try:
        class_name, confidence = predict(img)
        pred_banner.config(
            text=f"Classification: {class_name.upper()}   |   Confidence: {confidence:.1%}"
        )
        display_images(img, class_name, confidence, apply_filters(img))
    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))

root.mainloop()