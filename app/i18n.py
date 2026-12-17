"""Minimal Arabic/English UI dictionary.

Only presentation strings live here. Recognition, preprocessing, segmentation,
and model behaviour remain untouched.
"""

from __future__ import annotations

from typing import Any

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "brand_sub": "Handwriting intelligence",
        "local": "Local inference · no upload leaves this machine",
        "hero_kicker": "Arabic-Indic · computer vision",
        "hero_title": "Numbers read as<br/>a complete sequence.",
        "hero_body": (
            "Turn a photo, scan, or screenshot of handwritten Arabic-Indic digits "
            "into a clean, ordered readout — with the segmentation and per-digit "
            "evidence shown alongside the result."
        ),
        "badge_accuracy": "99.2% locked-test digit accuracy",
        "badge_pipeline": "2 models · 1 shared pipeline",
        "badge_local": "CPU-first, local",
        "art_note": "10 classes · one reading order",
        "side_workspace": "Raqm workspace",
        "controls": "Recognition controls",
        "language": "Language",
        "theme": "Theme",
        "theme_light": "Light",
        "theme_dark": "Dark",
        "lang_en": "English",
        "lang_ar": "العربية",
        "model": "Model",
        "model_help": "Both models receive the exact same crops and segmentation.",
        "model_cnn": "Custom CNN · from scratch",
        "model_resnet": "ResNet18 · transfer learning",
        "reading_order": "Reading order",
        "ltr": "Left to right",
        "rtl": "Right to left",
        "reading_help": (
            "LTR takes the visually leftmost digit first, the normal order for "
            "Arabic-Indic numeric strings. RTL is for right-to-left sheet layouts."
        ),
        "runtime": "Runtime",
        "checkpoint_ready": "Checkpoint ready · {size}",
        "checkpoint_missing": "Checkpoint missing.",
        "device": "Device: {device}",
        "dataset": "Dataset",
        "dataset_value": "MADBase · 70,000 digits · 700 writers",
        "pipeline": "Pipeline",
        "pipeline_value": "preprocess → segment → order → 28×28 → model → sequence",
        "tip": (
            "Tip: use a tight, high-contrast crop with one line of digits. "
            "A dot (٠) is treated as a valid digit."
        ),
        "input_kicker": "Input",
        "input_title": "Upload a handwritten number",
        "input_copy": (
            "The image may be a photo, scan, or screenshot. The model reads the "
            "full sequence."
        ),
        "uploader": "Drop a handwritten number",
        "uploader_help": "Recommended maximum size: {size} MB",
        "hint_png": "PNG · JPG · JPEG",
        "hint_line": "One line of digits",
        "hint_privacy": "No account, no cloud upload",
        "demo_expander": "No image handy? Try a generated demo page",
        "demo_label": "Demo number",
        "demo_placeholder": "Choose a sample…",
        "invalid_file": "That file is empty or is not a valid PNG/JPEG. Try another image.",
        "no_checkpoint": (
            "Train at least one model to enable recognition. The interface and "
            "error handling remain available."
        ),
        "recognition_disabled": (
            "Recognition is disabled until the selected checkpoint is available. "
            "The upload interface and error handling remain active."
        ),
        "empty_kicker": "Start here",
        "empty_title": "Drop in a handwritten number",
        "empty_copy": "PNG, JPG, or JPEG · one line of digits · clear contrast works best.",
        "step1_num": "01 · CAPTURE",
        "step1_title": "One line, clear ink",
        "step1_copy": (
            "Photograph flat paper or crop a screenshot. Keep the full number in frame."
        ),
        "step2_num": "02 · SEGMENT",
        "step2_title": "Contours, not guesses",
        "step2_copy": (
            "Noise is filtered, detached strokes are grouped, and zero dots are kept."
        ),
        "step3_num": "03 · READ",
        "step3_title": "Sequence and evidence",
        "step3_copy": (
            "Every crop is classified and shown with confidence and top-3 alternatives."
        ),
        "flow_image": "Image",
        "flow_preprocess": "Preprocess",
        "flow_segment": "Segment",
        "flow_order": "Order",
        "flow_classify": "Classify",
        "flow_reconstruct": "Reconstruct",
        "privacy_info": (
            "The locked MADBase test set is never updated by uploads. Images are "
            "processed in memory and are not written to disk."
        ),
        "spinner": "Preprocessing, segmenting, and reading…",
        "output_kicker": "Output",
        "output_title": "Recognition",
        "output_copy": "The reconstructed number and the evidence behind every digit.",
        "input_caption": "Input · {name}",
        "model_caption": "{model} · {device} · {ms:.0f} ms end-to-end",
        "sequence_kicker": "Sequence",
        "sequence_title": "Digit-by-digit readout",
        "sequence_copy": (
            "Crops are shown in the selected reading order. Open a tile for alternatives."
        ),
        "explain_kicker": "Explainability",
        "explain_title": "Inside the pipeline",
        "explain_copy": (
            "Inspect exactly what the preprocessing and segmentation stages produced."
        ),
        "model_details": "Model and run details",
        "metric_model": "Model",
        "metric_checkpoint": "Checkpoint",
        "metric_val": "Best validation",
        "metric_e2e": "End-to-end",
        "details_note1": (
            "Shared crop contract: 1 × 28 × 28 grayscale, white ink on black. "
            "ResNet performs its own 1→3 channel repeat, upsampling, and ImageNet "
            "normalization inside the model wrapper."
        ),
        "details_note2": (
            "Arabic-Indic digits are displayed as a numeric string. The zero dot "
            "is classified as a digit, not punctuation."
        ),
        "footer_left": "<b>Raqm</b> · Arabic-Indic handwritten number recognition",
        "footer_right": "MADBase · locked test set · 64 tests",
        "error_checkpoint": "Model checkpoint not found: {error}",
        "error_no_digits": (
            "No usable digits were detected. Try a tighter crop, stronger contrast, "
            "or a cleaner background.\n\nDetails: {error}"
        ),
        "error_image": "Image could not be loaded: {error}",
        "recognized_sequence": "Recognized sequence",
        "aggregate_confidence": "{pct:.1f}% aggregate confidence",
        "digit_count": "{count} digit{suffix}",
        "order": "{order} order",
        "ascii": "ASCII:",
        "min_conf": "minimum digit confidence: {pct:.1f}%",
        "ms_value": "{ms:.0f} ms",
        "top3": "Top 3 alternatives",
        "digit_alt": "Detected digit {index}: Arabic-Indic {arabic}, class {label}",
        "class_conf": "class {label} · {pct:.1f}%",
        "input_tab": "Input",
        "preprocessing_tab": "Preprocessing",
        "segmentation_tab": "Segmentation",
        "confidence_tab": "Confidence",
        "original_caption": "Uploaded image, unmodified",
        "original_note": (
            "The pipeline never trains on uploaded data. This image is processed "
            "in memory only."
        ),
        "grayscale": "Grayscale",
        "enhanced": "Ink-bright / illumination corrected",
        "binary": "Otsu binary mask",
        "canonical": "First canonical 28×28 input",
        "preprocess_note": (
            "Canonical contract: 28×28 grayscale, white ink on black, float [0,1]. "
            "The same crop representation is used by both models."
        ),
        "seg_caption": "Detected boxes in reading order",
        "seg_note": (
            "Candidate contours: {candidates} · kept groups: {kept} · merged: {merged} · "
            "touching splits: {splits} · reading order: {order}"
        ),
        "confidence_note": (
            "Softmax output for every detected crop. Hover or tap a bar to inspect "
            "the exact value."
        ),
        "digit_row": "Digit {index}",
    },
    "ar": {
        "brand_sub": "ذكاء الكتابة اليدوية",
        "local": "استدلال محلي · صورتك لا تغادر هذا الجهاز",
        "hero_kicker": "أرقام عربية-هندية · رؤية حاسوبية",
        "hero_title": "نقرأ العدد<br/>كتسلسل كامل.",
        "hero_body": (
            "حوّل صورة أو مسحًا ضوئيًا أو لقطة شاشة لأرقام عربية-هندية مكتوبة "
            "بخط اليد إلى قراءة مرتبة، مع إظهار التقطيع والأدلة لكل رقم."
        ),
        "badge_accuracy": "دقة 99.2% على مجموعة الاختبار المقفلة",
        "badge_pipeline": "نموذجان · خط أنابيب مشترك",
        "badge_local": "محلي، ويعمل على CPU أولًا",
        "art_note": "10 أصناف · ترتيب قراءة واحد",
        "side_workspace": "مساحة رقم",
        "controls": "إعدادات التعرف",
        "language": "اللغة",
        "theme": "المظهر",
        "theme_light": "فاتح",
        "theme_dark": "داكن",
        "lang_en": "English",
        "lang_ar": "العربية",
        "model": "النموذج",
        "model_help": "كلا النموذجين يستخدمان نفس القصّات ونفس التقطيع تمامًا.",
        "model_cnn": "شبكة CNN مخصّصة · من الصفر",
        "model_resnet": "ResNet18 · نقل تعلّم",
        "reading_order": "اتجاه القراءة",
        "ltr": "من اليسار لليمين",
        "rtl": "من اليمين لليسار",
        "reading_help": (
            "اتجاه LTR يأخذ الرقم الأيسر بصريًا أولًا، وهو الطبيعي للأعداد "
            "العربية-الهندية. أما RTL فللصفحات المرتبة من اليمين لليسار."
        ),
        "runtime": "التشغيل",
        "checkpoint_ready": "نقطة التحقق جاهزة · {size}",
        "checkpoint_missing": "نقطة التحقق مفقودة.",
        "device": "الجهاز: {device}",
        "dataset": "البيانات",
        "dataset_value": "MADBase · 70,000 رقم · 700 كاتب",
        "pipeline": "خط الأنابيب",
        "pipeline_value": "معالجة → تقطيع → ترتيب → 28×28 → نموذج → تسلسل",
        "tip": (
            "نصيحة: استخدم قصّة واضحة عالية التباين لسطر واحد من الأرقام. "
            "النقطة (٠) تُعامل كرقم صالح."
        ),
        "input_kicker": "الإدخال",
        "input_title": "ارفع عددًا مكتوبًا بخط اليد",
        "input_copy": "يمكن أن تكون الصورة فوتوغرافية أو مسحًا ضوئيًا أو لقطة شاشة. النموذج يقرأ التسلسل كاملًا.",
        "uploader": "أفلت عددًا مكتوبًا بخط اليد",
        "uploader_help": "الحجم الأقصى الموصى به: {size} ميجابايت",
        "hint_png": "PNG · JPG · JPEG",
        "hint_line": "سطر واحد من الأرقام",
        "hint_privacy": "بلا حساب وبلا رفع سحابي",
        "demo_expander": "لا توجد صورة؟ جرّب صفحة تجريبية",
        "demo_label": "عدد تجريبي",
        "demo_placeholder": "اختر نموذجًا…",
        "invalid_file": "الملف فارغ أو ليس صورة PNG/JPEG صالحة. جرّب صورة أخرى.",
        "no_checkpoint": "درّب نموذجًا واحدًا على الأقل لتفعيل التعرف. الواجهة ومعالجة الأخطاء متاحتان.",
        "recognition_disabled": "التعرف معطّل حتى تتوفر نقطة التحقق المختارة. واجهة الرفع ومعالجة الأخطاء ما زالت تعمل.",
        "empty_kicker": "ابدأ من هنا",
        "empty_title": "أفلت عددًا مكتوبًا بخط اليد",
        "empty_copy": "PNG أو JPG أو JPEG · سطر واحد من الأرقام · التباين الواضح أفضل.",
        "step1_num": "01 · الالتقاط",
        "step1_title": "سطر واحد وحبر واضح",
        "step1_copy": "صوّر الورق مسطحًا أو اقصص لقطة شاشة. أبقِ العدد كاملًا داخل الإطار.",
        "step2_num": "02 · التقطيع",
        "step2_title": "حدود لا تخمين",
        "step2_copy": "تُفلتر الضوضاء، وتُجمع القطع المنفصلة، وتُحفظ نقاط الصفر.",
        "step3_num": "03 · القراءة",
        "step3_title": "التسلسل والأدلة",
        "step3_copy": "تُصنّف كل قصّة وتُعرض مع الثقة وأفضل ثلاثة بدائل.",
        "flow_image": "صورة",
        "flow_preprocess": "معالجة",
        "flow_segment": "تقطيع",
        "flow_order": "ترتيب",
        "flow_classify": "تصنيف",
        "flow_reconstruct": "إعادة بناء",
        "privacy_info": "لا تُحدّث الصور المرفوعة مجموعة اختبار MADBase المقفلة. تُعالج الصور في الذاكرة ولا تُكتب على القرص.",
        "spinner": "جارٍ المعالجة والتقطيع والقراءة…",
        "output_kicker": "الخرج",
        "output_title": "نتيجة التعرف",
        "output_copy": "العدد المُعاد بناؤه والأدلة خلف كل رقم.",
        "input_caption": "الإدخال · {name}",
        "model_caption": "{model} · {device} · {ms:.0f} مللي ثانية",
        "sequence_kicker": "التسلسل",
        "sequence_title": "قراءة رقمًا برقم",
        "sequence_copy": "تُعرض القصّات بترتيب القراءة المختار. افتح أي بطاقة لعرض البدائل.",
        "explain_kicker": "التفسير",
        "explain_title": "داخل خط الأنابيب",
        "explain_copy": "افحص ما أنتجته مراحل المعالجة والتقطيع بدقة.",
        "model_details": "تفاصيل النموذج والتشغيل",
        "metric_model": "النموذج",
        "metric_checkpoint": "نقطة التحقق",
        "metric_val": "أفضل دقة تحقق",
        "metric_e2e": "الزمن الكلي",
        "details_note1": "عقد القصّة المشترك: 1 × 28 × 28 رمادي، حبر أبيض على أسود. يقوم غلاف ResNet داخليًا بتكرار القناة ورفع الدقة وتطبيع ImageNet.",
        "details_note2": "تُعرض الأرقام العربية-الهندية كسلسلة رقمية. نقطة الصفر تُصنّف كرقم وليست علامة ترقيم.",
        "footer_left": "<b>رقم</b> · التعرف على الأعداد المكتوبة بخط اليد بالأرقام العربية-الهندية",
        "footer_right": "MADBase · مجموعة اختبار مقفلة · 64 اختبارًا",
        "error_checkpoint": "لم يتم العثور على نقطة تحقق النموذج: {error}",
        "error_no_digits": "لم يتم اكتشاف أرقام صالحة. جرّب قصًا أضيق أو تباينًا أعلى أو خلفية أنظف.\n\nالتفاصيل: {error}",
        "error_image": "تعذّر تحميل الصورة: {error}",
        "recognized_sequence": "التسلسل المتعرَّف عليه",
        "aggregate_confidence": "ثقة كلية {pct:.1f}%",
        "digit_count": "الأرقام: {count}",
        "order": "اتجاه {order}",
        "ascii": "ASCII:",
        "min_conf": "أدنى ثقة لرقم: {pct:.1f}%",
        "ms_value": "{ms:.0f} مللي ثانية",
        "top3": "أفضل 3 بدائل",
        "digit_alt": "الرقم المكتشف {index}: {arabic}، الصنف {label}",
        "class_conf": "الصنف {label} · {pct:.1f}%",
        "input_tab": "الإدخال",
        "preprocessing_tab": "المعالجة",
        "segmentation_tab": "التقطيع",
        "confidence_tab": "الثقة",
        "original_caption": "الصورة المرفوعة كما هي",
        "original_note": "لا يتدرّب خط الأنابيب على الصور المرفوعة. تُعالج هذه الصورة في الذاكرة فقط.",
        "grayscale": "رمادي",
        "enhanced": "حبر ساطع / إضاءة مصححة",
        "binary": "قناع Otsu الثنائي",
        "canonical": "أول إدخال قانوني 28×28",
        "preprocess_note": "العقد القانوني: 28×28 رمادي، حبر أبيض على أسود، float [0,1]. نفس تمثيل القصّة يستخدمه النموذجان.",
        "seg_caption": "الصناديق المكتشفة بترتيب القراءة",
        "seg_note": "حدود مرشحة: {candidates} · مجموعات محفوظة: {kept} · مدموجة: {merged} · فصل التلامس: {splits} · الترتيب: {order}",
        "confidence_note": "مخرجات softmax لكل قصّة مكتشفة. مرّر أو اضغط على الشريط لرؤية القيمة الدقيقة.",
        "digit_row": "الرقم {index}",
    },
}


def t(lang: str, key: str, **values: Any) -> str:
    """Return a localized UI string, falling back to English."""
    table = STRINGS.get(lang, STRINGS["en"])
    template = table.get(key, STRINGS["en"].get(key, key))
    if values:
        try:
            return template.format(**values)
        except (KeyError, ValueError):
            return template
    return template
