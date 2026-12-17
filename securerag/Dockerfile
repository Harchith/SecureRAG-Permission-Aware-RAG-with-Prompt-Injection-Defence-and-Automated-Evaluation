FROM python:3.11-slim
WORKDIR /app
COPY requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt
COPY securerag ./securerag
ENV SECURERAG_BACKEND=mock
EXPOSE 8000
CMD ["uvicorn", "securerag.api:app", "--host", "0.0.0.0", "--port", "8000"]
