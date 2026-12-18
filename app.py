
from flask import Flask, render_template, request, session
import os
import cv2
import time
from werkzeug.utils import secure_filename

from config import UPLOAD_FOLDER, OUTPUT_FOLDER, OVERLAY_FOLDER
from model import load_model
from predict import predict

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(24))

# Configuration
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Create folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(OVERLAY_FOLDER, exist_ok=True)

# Load model
print("🔄 Loading model...")
model = load_model()
print("✅ Model loaded successfully")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Language translations
TRANSLATIONS = {
    'en': {
        'title': '🦷 Dental Tooth Segmentation',
        'subtitle': 'AI-powered segmentation using U-Net',
        'upload_title': '📤 Upload Dental X-ray Image',
        'upload_subtitle': 'Drag & drop or click to browse',
        'choose_file': 'Choose File',
        'no_file': 'No file chosen',
        'predict': 'Predict',
        'processing': 'Processing...',
        'results': 'Segmentation Results',
        'complete': 'Complete',
        'original': 'Original',
        'mask': 'Mask',
        'overlay': 'Overlay',
        'input': 'Input',
        'prediction': 'Prediction',
        'visualization': 'Visualization',
        'new_image': 'New Image',
        'powered_by': 'Powered by U-Net',
        'select_image': 'Please select an image first',
        'image_uploaded': 'Image uploaded successfully',
        'image_dropped': 'Image dropped successfully',
        'processing_image': 'Processing your image...',
        'footer_text': 'Advanced Dental AI Segmentation',
        'time': 'Time',
        'designed_by': 'Designed by Eng: Abdelghany Omar'
    },
    'ar': {
        'title': '🦷 تجزئة الأسنان بالأشعة',
        'subtitle': 'تجزئة ذكية باستخدام تقنية U-Net',
        'upload_title': '📤 تحميل صورة أشعة الأسنان',
        'upload_subtitle': 'اسحب الصورة أو اضغط للاختيار',
        'choose_file': 'اختر ملف',
        'no_file': 'لم يتم اختيار ملف',
        'predict': 'تجزئة',
        'processing': 'جاري المعالجة...',
        'results': 'نتائج التجزئة',
        'complete': 'مكتمل',
        'original': 'الصورة الأصلية',
        'mask': 'القناع',
        'overlay': 'التراكب',
        'input': 'مدخلات',
        'prediction': 'التوقع',
        'visualization': 'عرض مرئي',
        'new_image': 'صورة جديدة',
        'powered_by': 'يعمل بتقنية U-Net',
        'select_image': 'الرجاء اختيار صورة أولاً',
        'image_uploaded': 'تم رفع الصورة بنجاح',
        'image_dropped': 'تم سحب الصورة بنجاح',
        'processing_image': 'جاري معالجة الصورة...',
        'footer_text': 'تجزئة الأسنان المتقدمة بالذكاء الاصطناعي',
        'time': 'الوقت',
        'designed_by': 'تصميم مهندس: عبدالغني عمر'
    }
}

@app.route("/")
def home():
    lang = session.get('lang', 'en')
    screen_size = session.get('screen_size', 'medium')
    return render_template("index.html", lang=lang, t=TRANSLATIONS.get(lang, TRANSLATIONS['en']), screen_size=screen_size)

@app.route("/set_lang/<lang>")
def set_lang(lang):
    if lang in ['en', 'ar']:
        session['lang'] = lang
    return home()

@app.route("/set_screen_size/<size>")
def set_screen_size(size):
    if size in ['small', 'medium', 'large']:
        session['screen_size'] = size
    return home()

@app.route("/predict", methods=["POST"])
def inference():
    lang = session.get('lang', 'en')
    t = TRANSLATIONS.get(lang, TRANSLATIONS['en'])
    start_time = time.time()

    if "image" not in request.files:
        return "No image uploaded", 400

    file = request.files["image"]

    if file.filename == "":
        return "Please choose an image", 400

    if not allowed_file(file.filename):
        return "Invalid file type. Please upload an image.", 400

    filename = secure_filename(file.filename)
    timestamp = int(time.time())
    name, ext = os.path.splitext(filename)
    unique_filename = f"{name}_{timestamp}{ext}"

    image_path = os.path.join(UPLOAD_FOLDER, unique_filename)
    file.save(image_path)

    try:
        original, mask, overlay = predict(image_path, model)

        mask_filename = f"mask_{timestamp}{ext}"
        overlay_filename = f"overlay_{timestamp}{ext}"

        mask_path = os.path.join(OUTPUT_FOLDER, mask_filename)
        overlay_path = os.path.join(OVERLAY_FOLDER, overlay_filename)

        cv2.imwrite(mask_path, mask * 255)
        cv2.imwrite(overlay_path, overlay)

        processing_time = round(time.time() - start_time, 2)

        screen_size = session.get('screen_size', 'medium')

        return render_template(
            "index.html",
            lang=lang,
            t=t,
            screen_size=screen_size,
            original="uploads/" + unique_filename,
            mask="outputs/" + mask_filename,
            overlay="overlays/" + overlay_filename,
            processing_time=processing_time
        )

    except Exception as e:
        return f"Error processing image: {str(e)}", 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
