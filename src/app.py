import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import joblib
from collections import Counter


# ============================================================
# IMPORT FEATURE EXTRACTION
# ============================================================

from features import extract_features


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = joblib.load("texture_model.pkl")


# ============================================================
# TEXTURE CLASSES
# ============================================================

class_names = [
    "Grass",
    "Bark",
    "Straw",
    "Herringbone",
    "Wool",
    "Leather",
    "Sand",
    "Water",
    "Wood",
    "Raffia",
    "Pigskin",
    "Brick",
    "Plastic_Bubbles"
]


# ============================================================
# COLORS
# ============================================================

BG_COLOR = "#101827"

CARD_COLOR = "#182235"

CARD_COLOR_2 = "#1F2D44"

TEXT_COLOR = "#F8FAFC"

SECONDARY_TEXT = "#94A3B8"

ACCENT_COLOR = "#38BDF8"

ACCENT_COLOR_2 = "#22C55E"

BUTTON_COLOR = "#2563EB"

BUTTON_HOVER = "#1D4ED8"

BORDER_COLOR = "#334155"


# ============================================================
# GLOBAL VARIABLES
# ============================================================

selected_image_path = None

image_photo = None


# ============================================================
# SELECT IMAGE
# ============================================================

def select_image():

    global selected_image_path
    global image_photo

    selected_image_path = filedialog.askopenfilename(

        title="Select Texture Image",

        filetypes=[
            (
                "Image Files",
                "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"
            ),
            (
                "All Files",
                "*.*"
            )
        ]
    )

    if not selected_image_path:
        return

    try:

        image = Image.open(
            selected_image_path
        )

        # Display image
        image.thumbnail(
            (500, 350)
        )

        image_photo = ImageTk.PhotoImage(
            image
        )

        image_label.config(
            image=image_photo,
            text=""
        )

        image_label.image = image_photo

        # File name
        file_name = selected_image_path.split("/")[-1]

        file_name_label.config(
            text=file_name
        )

        # Reset result
        prediction_value.config(
            text="Waiting..."
        )

        confidence_value.config(
            text="--"
        )

        patches_value.config(
            text="--"
        )

        status_value.config(
            text="Image loaded successfully"
        )

    except Exception as e:

        messagebox.showerror(
            "Image Error",
            f"Could not open image.\n\n{e}"
        )


# ============================================================
# ANALYZE TEXTURE
# ============================================================

def analyze_texture():

    global selected_image_path

    print()
    print("==============================")
    print("ANALYZE BUTTON PRESSED")
    print("==============================")


    # ========================================================
    # CHECK IMAGE
    # ========================================================

    if selected_image_path is None:

        messagebox.showwarning(
            "No Image",
            "Please select a texture image first."
        )

        return


    # ========================================================
    # UPDATE STATUS
    # ========================================================

    status_value.config(
        text="Analyzing texture..."
    )

    root.update_idletasks()


    try:

        # ====================================================
        # READ IMAGE
        # ====================================================

        image = cv2.imread(
            selected_image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise ValueError(
                "Unable to read the selected image."
            )


        # ====================================================
        # IMAGE INFORMATION
        # ====================================================

        height, width = image.shape

        print(
            f"Image size: {width} x {height}"
        )


        # ====================================================
        # PATCH SETTINGS
        # ====================================================

        patch_size = 128

        predictions = []

        probabilities = []


        # ====================================================
        # DIVIDE IMAGE INTO 128 × 128 PATCHES
        # ====================================================

        for y in range(
            0,
            height - patch_size + 1,
            patch_size
        ):

            for x in range(
                0,
                width - patch_size + 1,
                patch_size
            ):

                patch = image[
                    y:y + patch_size,
                    x:x + patch_size
                ]


                # =================================================
                # EXTRACT GLCM + LBP FEATURES
                # =================================================

                features = extract_features(
                    patch
                )

                features = np.array(
                    features
                ).reshape(
                    1,
                    -1
                )


                # =================================================
                # SVM PREDICTION
                # =================================================

                prediction = model.predict(
                    features
                )[0]

                predictions.append(
                    prediction
                )


                # =================================================
                # PREDICTION PROBABILITY
                # =================================================

                probability = model.predict_proba(
                    features
                )[0]

                probabilities.append(
                    probability
                )


        # ====================================================
        # CHECK PATCHES
        # ====================================================

        if len(predictions) == 0:

            messagebox.showerror(
                "Image Too Small",
                "The selected image is too small.\n\n"
                "Please select an image larger than "
                "128 × 128 pixels."
            )

            status_value.config(
                text="Image too small"
            )

            return


        # ====================================================
        # MAJORITY VOTING
        # ====================================================

        prediction_counts = Counter(
            predictions
        )


        # Most frequently predicted class
        predicted_texture = (
            prediction_counts
            .most_common(1)[0][0]
        )


        # Number of patches supporting
        # the winning class
        winning_count = prediction_counts[
            predicted_texture
        ]


        # ====================================================
        # CONFIDENCE SCORE
        # ====================================================

        average_probability = np.mean(
            probabilities,
            axis=0
        )


        # Find class index
        class_index = list(
            model.classes_
        ).index(
            predicted_texture
        )


        confidence = (
            average_probability[class_index]
            * 100
        )


        # ====================================================
        # MAJORITY VOTE PERCENTAGE
        # ====================================================

        vote_percentage = (
            winning_count
            /
            len(predictions)
        ) * 100


        # ====================================================
        # DISPLAY PREDICTION
        # ====================================================

        prediction_value.config(
            text=predicted_texture
        )


        # ====================================================
        # DISPLAY CONFIDENCE
        # ====================================================

        confidence_value.config(
            text=f"{confidence:.2f}%"
        )


        # ====================================================
        # DISPLAY PATCH COUNT
        # ====================================================

        patches_value.config(
            text=str(
                len(predictions)
            )
        )


        # ====================================================
        # DISPLAY STATUS
        # ====================================================

        status_value.config(
            text=(
                f"Analysis completed | "
                f"Majority vote: "
                f"{winning_count}/{len(predictions)} "
                f"({vote_percentage:.2f}%)"
            )
        )


        # ====================================================
        # PRINT RESULT
        # ====================================================

        print(
            f"Prediction: {predicted_texture}"
        )

        print(
            f"Confidence: {confidence:.2f}%"
        )

        print(
            f"Patches analyzed: {len(predictions)}"
        )

        print(
            f"Votes: {winning_count}"
        )

        print(
            f"Vote percentage: {vote_percentage:.2f}%"
        )

        print("==============================")
        print()


    except Exception as e:

        status_value.config(
            text="Analysis failed"
        )

        messagebox.showerror(
            "Analysis Error",
            f"An error occurred:\n\n{e}"
        )

        print(
            "ERROR:",
            e
        )


# ============================================================
# RESET
# ============================================================

def reset_system():

    global selected_image_path
    global image_photo

    selected_image_path = None

    image_photo = None


    # Reset image
    image_label.config(
        image="",
        text="No texture image selected"
    )

    image_label.image = None


    # Reset file name
    file_name_label.config(
        text="No file selected"
    )


    # Reset prediction
    prediction_value.config(
        text="Waiting..."
    )


    # Reset confidence
    confidence_value.config(
        text="--"
    )


    # Reset patches
    patches_value.config(
        text="--"
    )


    # Reset status
    status_value.config(
        text="Ready for analysis"
    )


# ============================================================
# MAIN WINDOW
# ============================================================

root = tk.Tk()

root.title(
    "Texture Analysis System"
)


# ============================================================
# LAPTOP-FRIENDLY WINDOW SIZE
# ============================================================

root.geometry(
    "950x650"
)

root.minsize(
    800,
    550
)

root.resizable(
    True,
    True
)

root.configure(
    bg=BG_COLOR
)


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(
    root,
    bg=BG_COLOR
)

header.pack(
    fill="x",
    padx=25,
    pady=(18, 8)
)


# ============================================================
# TITLE
# ============================================================

title = tk.Label(
    header,
    text="TEXTURE ANALYSIS SYSTEM",
    font=("Segoe UI", 22, "bold"),
    fg=TEXT_COLOR,
    bg=BG_COLOR
)

title.pack(
    anchor="w"
)


# ============================================================
# SUBTITLE
# ============================================================

subtitle = tk.Label(
    header,
    text="GLCM + LBP Feature Extraction  •  SVM Classification",
    font=("Segoe UI", 10),
    fg=SECONDARY_TEXT,
    bg=BG_COLOR
)

subtitle.pack(
    anchor="w",
    pady=(4, 0)
)


# ============================================================
# MAIN CONTENT
# ============================================================

main_frame = tk.Frame(
    root,
    bg=BG_COLOR
)

main_frame.pack(
    fill="both",
    expand=True,
    padx=25,
    pady=10
)


# ============================================================
# LEFT CARD - IMAGE
# ============================================================

image_card = tk.Frame(
    main_frame,
    bg=CARD_COLOR,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1
)

image_card.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 8)
)


# ============================================================
# IMAGE TITLE
# ============================================================

image_title = tk.Label(
    image_card,
    text="TEXTURE IMAGE",
    font=("Segoe UI", 13, "bold"),
    fg=TEXT_COLOR,
    bg=CARD_COLOR
)

image_title.pack(
    anchor="w",
    padx=18,
    pady=(15, 3)
)


# ============================================================
# DESCRIPTION
# ============================================================

image_description = tk.Label(
    image_card,
    text="Upload a texture image for classification",
    font=("Segoe UI", 9),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR
)

image_description.pack(
    anchor="w",
    padx=18
)


# ============================================================
# IMAGE DISPLAY AREA
# ============================================================

image_display = tk.Frame(
    image_card,
    bg="#0B1220",
    highlightbackground=BORDER_COLOR,
    highlightthickness=1
)

image_display.pack(
    fill="both",
    expand=True,
    padx=18,
    pady=12
)


# ============================================================
# IMAGE LABEL
# ============================================================

image_label = tk.Label(
    image_display,
    text="No texture image selected",
    font=("Segoe UI", 11),
    fg=SECONDARY_TEXT,
    bg="#0B1220"
)

image_label.pack(
    expand=True
)


# ============================================================
# FILE NAME
# ============================================================

file_name_label = tk.Label(
    image_card,
    text="No file selected",
    font=("Segoe UI", 9),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR
)

file_name_label.pack(
    pady=(0, 8)
)


# ============================================================
# BUTTONS
# ============================================================

button_frame = tk.Frame(
    image_card,
    bg=CARD_COLOR
)

button_frame.pack(
    pady=(0, 15)
)


# ============================================================
# UPLOAD BUTTON
# ============================================================

upload_button = tk.Button(
    button_frame,
    text="📁  UPLOAD IMAGE",
    font=("Segoe UI", 10, "bold"),
    fg="white",
    bg=BUTTON_COLOR,
    activebackground=BUTTON_HOVER,
    activeforeground="white",
    relief="flat",
    bd=0,
    padx=14,
    pady=9,
    cursor="hand2",
    command=select_image
)

upload_button.grid(
    row=0,
    column=0,
    padx=4
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze_button = tk.Button(
    button_frame,
    text="🔍  ANALYZE TEXTURE",
    font=("Segoe UI", 10, "bold"),
    fg="white",
    bg=ACCENT_COLOR_2,
    activebackground="#16A34A",
    activeforeground="white",
    relief="flat",
    bd=0,
    padx=14,
    pady=9,
    cursor="hand2",
    command=analyze_texture
)

analyze_button.grid(
    row=0,
    column=1,
    padx=4
)


# ============================================================
# RESET BUTTON
# ============================================================

reset_button = tk.Button(
    button_frame,
    text="↻  RESET",
    font=("Segoe UI", 10, "bold"),
    fg=TEXT_COLOR,
    bg=CARD_COLOR_2,
    activebackground=BORDER_COLOR,
    activeforeground=TEXT_COLOR,
    relief="flat",
    bd=0,
    padx=14,
    pady=9,
    cursor="hand2",
    command=reset_system
)

reset_button.grid(
    row=0,
    column=2,
    padx=4
)


# ============================================================
# RIGHT CARD - RESULT
# ============================================================

result_card = tk.Frame(
    main_frame,
    bg=CARD_COLOR,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    width=340
)

result_card.pack(
    side="right",
    fill="y",
    padx=(8, 0)
)

result_card.pack_propagate(
    False
)


# ============================================================
# RESULT HEADING
# ============================================================

result_title = tk.Label(
    result_card,
    text="ANALYSIS RESULT",
    font=("Segoe UI", 13, "bold"),
    fg=TEXT_COLOR,
    bg=CARD_COLOR
)

result_title.pack(
    anchor="w",
    padx=18,
    pady=(18, 3)
)


# ============================================================
# RESULT SUBTITLE
# ============================================================

result_subtitle = tk.Label(
    result_card,
    text="SVM texture classification output",
    font=("Segoe UI", 9),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR
)

result_subtitle.pack(
    anchor="w",
    padx=18
)


# ============================================================
# PREDICTION BOX
# ============================================================

prediction_box = tk.Frame(
    result_card,
    bg=CARD_COLOR_2
)

prediction_box.pack(
    fill="x",
    padx=18,
    pady=(20, 8)
)


tk.Label(
    prediction_box,
    text="PREDICTED TEXTURE",
    font=("Segoe UI", 8, "bold"),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR_2
).pack(
    pady=(12, 3)
)


prediction_value = tk.Label(
    prediction_box,
    text="Waiting...",
    font=("Segoe UI", 20, "bold"),
    fg=ACCENT_COLOR,
    bg=CARD_COLOR_2,
    wraplength=270
)

prediction_value.pack(
    pady=(0, 12)
)


# ============================================================
# CONFIDENCE BOX
# ============================================================

confidence_box = tk.Frame(
    result_card,
    bg=CARD_COLOR_2
)

confidence_box.pack(
    fill="x",
    padx=18,
    pady=5
)


tk.Label(
    confidence_box,
    text="CONFIDENCE",
    font=("Segoe UI", 8, "bold"),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR_2
).pack(
    pady=(10, 1)
)


confidence_value = tk.Label(
    confidence_box,
    text="--",
    font=("Segoe UI", 21, "bold"),
    fg=ACCENT_COLOR_2,
    bg=CARD_COLOR_2
)

confidence_value.pack(
    pady=(0, 10)
)


# ============================================================
# PATCHES BOX
# ============================================================

patch_box = tk.Frame(
    result_card,
    bg=CARD_COLOR_2
)

patch_box.pack(
    fill="x",
    padx=18,
    pady=5
)


tk.Label(
    patch_box,
    text="PATCHES ANALYZED",
    font=("Segoe UI", 8, "bold"),
    fg=SECONDARY_TEXT,
    bg=CARD_COLOR_2
).pack(
    pady=(10, 1)
)


patches_value = tk.Label(
    patch_box,
    text="--",
    font=("Segoe UI", 19, "bold"),
    fg=TEXT_COLOR,
    bg=CARD_COLOR_2
)

patches_value.pack(
    pady=(0, 10)
)


# ============================================================
# STATUS BAR
# ============================================================

status_frame = tk.Frame(
    root,
    bg="#0B1220",
    height=35
)

status_frame.pack(
    fill="x",
    side="bottom"
)


status_label = tk.Label(
    status_frame,
    text="STATUS:",
    font=("Segoe UI", 8, "bold"),
    fg=ACCENT_COLOR,
    bg="#0B1220"
)

status_label.pack(
    side="left",
    padx=(25, 7)
)


status_value = tk.Label(
    status_frame,
    text="Ready for analysis",
    font=("Segoe UI", 8),
    fg=SECONDARY_TEXT,
    bg="#0B1220"
)

status_value.pack(
    side="left"
)


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()