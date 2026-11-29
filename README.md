# OpenCV Uygulamaları 📷

[PyImageSearch](https://pyimagesearch.com) eğitimlerini takip ederek adım adım geliştirdiğim OpenCV uygulamaları:
komut satırı argümanlarından başlayıp doküman tarayıcı, optik form okuyucu, yüz tanıma ve nesne takibi gibi projelere kadar.

*Step-by-step OpenCV projects inspired by PyImageSearch tutorials: document scanner, OMR, face recognition, object tracking and more.*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
[![syntax check](https://github.com/sumeyyenuresin/PyimageSearch/actions/workflows/syntax.yml/badge.svg)](https://github.com/sumeyyenuresin/PyimageSearch/actions/workflows/syntax.yml)

## 📚 İçerik

### Adım 2 — [argparse](Step2_pythonArgparseTutorial)
Komut satırından parametre alan scriptler yazma; argparse ile basit örnekler ve şekil sayacı.

### Adım 3 — [OpenCV temelleri](Step3_openCV)
Temel işlemler, geometrik dönüşümler, filtreleme, eşikleme ve konturlar, nesne sayma.

### Adım 4 — [Mini projeler](Step4_openCV_miniProje)

| Dosya | Proje |
|---|---|
| `document_scanner.py` | Perspektif dönüşümüyle doküman tarayıcı |
| `simple_omr.py` | Optik form (cevap kâğıdı) okuma |
| `shape_detector.py` | Geometrik şekil tespiti |
| `color_detect.py` | Renk tespiti |
| `rotate_image.py` | Görüntüyü kırpmadan döndürme |
| `montage.py` | Birden çok görüntüden montaj oluşturma |

### Adım 5 — [Gelişmiş OpenCV projeleri](Step5_Gelismis_OpenCV_Projeleri)

| Dosya | Proje |
|---|---|
| `face_recognition.py` | Yüz tespiti ve tanıma |
| `object_tracking.py` | KCF, CSRT, MOSSE, MIL ve diğer takip algoritmalarıyla nesne takibi |
| `motion_detection.py` | Arka plan çıkarma (MOG2, KNN) ve kare farkıyla hareket tespiti |
| `text_detection_ocr.py` | EasyOCR ve Tesseract ile metin tespiti ve okuma |

## 🚀 Kurulum

```bash
git clone https://github.com/sumeyyenuresin/PyimageSearch.git
cd PyimageSearch
pip install -r requirements.txt
```

Scriptler komut satırı argümanlarıyla çalışır, örneğin:

```bash
cd Step4_openCV_miniProje
python document_scanner.py --help
```

> **Not:** `face_recognition` paketi `dlib` gerektirir; `pytesseract` için bilgisayarda
> [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) kurulu olmalıdır.

## 🛠 Kullanılan teknolojiler

Python · OpenCV · NumPy · imutils · scikit-learn · Matplotlib · face_recognition · EasyOCR · Tesseract
