import os
import cv2
import numpy as np
import urllib.request
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse

app = FastAPI()

# ONNX 모델 다운로드 URL
MODEL_URL = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
MODEL_PATH = "emotion-ferplus-8.onnx"

# 모델이 없으면 다운로드
if not os.path.exists(MODEL_PATH):
    print("Downloading ONNX model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Downloaded ONNX model.")

# ONNX 모델 및 얼굴 인식(Haar Cascade) 모델 로드
emotion_net = cv2.dnn.readNetFromONNX(MODEL_PATH)
cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_path)

# 8가지 표정 매핑 (FER+ ONNX 모델 기준)
EMOTION_LABELS = ['neutral', 'happy', 'surprise', 'sad', 'angry', 'disgust', 'fear', 'contempt']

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
        # 업로드된 이미지 파일을 메모리에서 읽어옵니다.
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"success": False, "error": "유효하지 않은 이미지 파일입니다."}

        # 그레이스케일로 변환
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 얼굴 검출
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if len(faces) == 0:
            # 명확한 인식에 실패했으나 강제로 분석. 전체 이미지를 64x64로 리사이즈
            face_img = cv2.resize(gray, (64, 64))
        else:
            # 첫 번째 발견된 얼굴을 사용
            x, y, w, h = faces[0]
            face_crop = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_crop, (64, 64))

        # 1x1x64x64 차원의 float32로 변환
        blob = cv2.dnn.blobFromImage(face_img, scalefactor=1.0, size=(64, 64), mean=(0, 0, 0), swapRB=False, crop=False)
        
        emotion_net.setInput(blob)
        out = emotion_net.forward()
        
        # Softmax 변환 (퍼센트로 변환)
        scores = softmax(out[0])
        emotions_dict = {EMOTION_LABELS[i]: float(scores[i] * 100) for i in range(len(EMOTION_LABELS))}
        
        # 가장 높은 확률의 표정
        dominant_index = np.argmax(scores)
        dominant_emotion = EMOTION_LABELS[dominant_index]
        
        return {
            "success": True,
            "dominant_emotion": dominant_emotion,
            "emotions": emotions_dict
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
