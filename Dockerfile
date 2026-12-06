FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY wol_proxy.py .
EXPOSE 18888
CMD ["python", "wol_proxy.py"]
