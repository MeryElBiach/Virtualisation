FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

COPY requirements.txt .

RUN python -m pip install --no-cache-dir --timeout 120 --retries 5 --index-url https://pypi.org/simple -r requirements.txt

RUN python -m pip install --no-cache-dir --timeout 120 --retries 5 torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu

COPY src/ /app/src/

CMD ["python", "-c", "import torch; print(torch.__version__)"]