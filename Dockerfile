FROM python:3.13-slim

RUN useradd --create-home app
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
RUN mkdir .chroma .data && chown app .chroma .data

USER app
# Download the embedding model now so the container starts without fetching it.
RUN python -c "from iops_agent.embeddings import count_tokens; count_tokens('')"
COPY data ./data

EXPOSE 8000
CMD ["uvicorn", "iops_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
