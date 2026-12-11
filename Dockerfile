FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
COPY requirements.txt .
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export PIP_CERT=/run/secrets/build_ca; fi \
    && pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY assignment5 ./assignment5
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export REQUESTS_CA_BUNDLE=/run/secrets/build_ca; fi \
    && python -m assignment5.train && rm -rf /root/.cache/huggingface
EXPOSE 8000
CMD ["uvicorn", "assignment5.api:app", "--host", "0.0.0.0", "--port", "8000"]
