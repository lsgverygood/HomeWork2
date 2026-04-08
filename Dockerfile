FROM python:3.11-slim

# 작업 디렉토리 설정
WORKDIR /app

# OpenCV Headless가 필요로 할 수 있는 최소한의 시스템 패키지 설치 및 캐시 정리
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 종속성 파일 복사 및 설치 (캐싱 활용을 위해 코드 복사 전에 먼저 실행)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 앱 실행 시 지연을 방지하기 위해 ONNX 모델을 이미지 빌드 단계에서 미리 다운로드
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx', 'emotion-ferplus-8.onnx')"

# 앱 코드 복사
COPY . .

# FastAPI 기본 포트 노출
EXPOSE 8000

# 앱 실행 (reload 없이 프로덕션 모드)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
