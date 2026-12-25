FROM node:22-bookworm-slim AS frontend-build

WORKDIR /app/frontend
COPY interface_web/frontend/package.json interface_web/frontend/package-lock.json ./
RUN npm ci
COPY interface_web/frontend/ ./
ARG VITE_PROMPTGUARD_CODE_REQUIRED=true
ENV VITE_PROMPTGUARD_CODE_REQUIRED=${VITE_PROMPTGUARD_CODE_REQUIRED}
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PROMPTGUARD_PUBLIC_MODE=true \
    PROMPTGUARD_DATA_DIR=/data \
    PORT=7860

RUN useradd --create-home --uid 1000 user
RUN mkdir -p /data && chown 1000:1000 /data
WORKDIR /app

COPY interface_web/backend/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=1000:1000 interface_web/backend/ /app/interface_web/backend/
COPY --chown=1000:1000 --from=frontend-build /app/frontend/dist/ /app/interface_web/backend/static/
COPY --chown=1000:1000 archives/modeles_injection_prompt.zip /app/archives/modeles_injection_prompt.zip

WORKDIR /app/interface_web/backend
USER 1000:1000
EXPOSE 7860
CMD ["sh", "-c", "python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
