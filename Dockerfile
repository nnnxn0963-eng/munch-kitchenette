FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir .
RUN mkdir -p /data
WORKDIR /data
ENV KITCHENETTE_SERVER_HOST=0.0.0.0
CMD ["sh", "-c", "kitchenette serve --host 0.0.0.0 --port ${PORT:-8765}"]
