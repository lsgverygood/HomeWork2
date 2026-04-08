FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download all models (Emotion, Age, Gender) at build time
RUN python -c "import urllib.request, os; urllib.request.urlretrieve('https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx', 'emotion-ferplus-8.onnx')"
RUN python -c "import urllib.request, os; urllib.request.urlretrieve('https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_net_definitions/deploy.prototxt', 'age_deploy.prototxt')"
RUN python -c "import urllib.request, os; urllib.request.urlretrieve('https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/age_net.caffemodel', 'age_net.caffemodel')"
RUN python -c "import urllib.request, os; urllib.request.urlretrieve('https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_net_definitions/deploy.prototxt', 'gender_deploy.prototxt')"
RUN python -c "import urllib.request, os; urllib.request.urlretrieve('https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/gender_net.caffemodel', 'gender_net.caffemodel')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
