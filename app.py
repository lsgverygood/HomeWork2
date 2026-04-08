import os
import cv2
import numpy as np
import urllib.request
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse

app = FastAPI()

# 다운로드할 모든 모델 경로 및 URL (표정, 나이, 성별)
MODELS = {
    "emotion": {
        "url": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "path": "emotion-ferplus-8.onnx"
    },
    "age_prototxt": {
        "url": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_net_definitions/deploy.prototxt",
        "path": "age_deploy.prototxt"
    },
    "age_model": {
        "url": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/age_net.caffemodel",
        "path": "age_net.caffemodel"
    },
    "gender_prototxt": {
        "url": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_net_definitions/deploy.prototxt",
        "path": "gender_deploy.prototxt"
    },
    "gender_model": {
        "url": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/gender_net.caffemodel",
        "path": "gender_net.caffemodel"
    }
}

# 서버 시작 전 누락된 모델이 있다면 일괄 다운로드
for name, info in MODELS.items():
    if not os.path.exists(info["path"]):
        print(f"Downloading {name} model...")
        urllib.request.urlretrieve(info["url"], info["path"])
        print(f"Downloaded {name} model.")

# 각 AI 모델 메모리에 로드
emotion_net = cv2.dnn.readNetFromONNX(MODELS["emotion"]["path"])
age_net = cv2.dnn.readNetFromCaffe(MODELS["age_prototxt"]["path"], MODELS["age_model"]["path"])
gender_net = cv2.dnn.readNetFromCaffe(MODELS["gender_prototxt"]["path"], MODELS["gender_model"]["path"])

# 얼굴 찾기 하르 카스케이드 로드
cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_path)

# 출력 결과 라벨
EMOTION_LABELS = ['neutral', 'happy', 'surprise', 'sad', 'angry', 'disgust', 'fear', 'contempt']
AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_LIST = ['Male', 'Female']
# 머신러닝 모델들 용 이미지 정규화 평균값 (BGR 기준)
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/analyze")
async def analyze_face(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"success": False, "error": "유효하지 않은 이미지 파일입니다."}
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if len(faces) == 0:
            face_gray = cv2.resize(gray, (64, 64))
            face_bgr = cv2.resize(img, (227, 227))
        else:
            x, y, w, h = faces[0]
            # 표정용 흑백 잘라내기
            face_crop_gray = gray[y:y+h, x:x+w]
            face_gray = cv2.resize(face_crop_gray, (64, 64))
            
            # 나이/성별용 BGR 해상도 잘라내기 (약간 여유 마진을 줍니다)
            margin = int(w * 0.1)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(img.shape[1], x + w + margin)
            y2 = min(img.shape[0], y + h + margin)
            face_crop_bgr = img[y1:y2, x1:x2]
            face_bgr = cv2.resize(face_crop_bgr, (227, 227))

        # 1. 성별/나이 분석 (BGR 이미지 사용)
        blob_bgr = cv2.dnn.blobFromImage(face_bgr, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        
        gender_net.setInput(blob_bgr)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]
        
        age_net.setInput(blob_bgr)
        age_preds = age_net.forward()
        age = AGE_LIST[age_preds[0].argmax()]

        # 2. 표정 분석 (Grayscale 이미지 사용)
        blob_gray = cv2.dnn.blobFromImage(face_gray, scalefactor=1.0, size=(64, 64), mean=(0, 0, 0), swapRB=False, crop=False)
        emotion_net.setInput(blob_gray)
        out = emotion_net.forward()
        
        scores = softmax(out[0])
        emotions_dict = {EMOTION_LABELS[i]: float(scores[i] * 100) for i in range(len(EMOTION_LABELS))}
        
        dominant_index = np.argmax(scores)
        dominant_emotion = EMOTION_LABELS[dominant_index]
        
        return {
            "success": True,
            "dominant_emotion": dominant_emotion,
            "emotions": emotions_dict,
            "age": age,
            "gender": gender
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
