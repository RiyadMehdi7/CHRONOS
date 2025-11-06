FROM mambaorg/micromamba:latest

WORKDIR /workspace

COPY env/conda.yml /tmp/conda.yml

RUN micromamba install -y -n base -f /tmp/conda.yml && \
    micromamba clean --all --yes

COPY . /workspace

ENV PYTHONPATH="/workspace/src"

RUN pip install --no-cache-dir -e .

CMD ["python", "-m", "chronos.cli.simulate", "data/", "--n-employees", "200", "--months", "12", "--seed", "0"]

