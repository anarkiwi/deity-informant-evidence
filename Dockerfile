ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-trixie AS base
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PATH="/venv/bin:${PATH}"
WORKDIR /src
RUN python -m venv /venv
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb')); \
print(*p['build-system']['requires'], *p['project']['dependencies'], 'build', 'pytest', sep='\n')" > /requirements.txt \
    && pip install --no-cache-dir -r /requirements.txt

FROM base AS build
COPY README.md LICENSE NOTICE MANIFEST.in ./
COPY docs docs
COPY deity_informant_evidence deity_informant_evidence
COPY tests tests
COPY tools tools
RUN python -m build --no-isolation --outdir /dist \
    && pip install --no-deps /dist/*.whl
WORKDIR /checks
COPY tests/test_core.py tests/test_copies.py tests/test_archive.py ./
RUN pytest -q test_core.py test_copies.py test_archive.py

FROM python:${PYTHON_VERSION}-slim-trixie AS bare
WORKDIR /src
COPY --from=build /dist /dist
COPY pyproject.toml tools/bare_imports.py ./
RUN pip install --no-cache-dir /dist/*.whl && pip check && python bare_imports.py > /bare.txt

FROM base AS test
RUN apt-get update && apt-get install -y --no-install-recommends binutils \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print(*(r for group in p['optional-dependencies'].values() for r in group if not r.startswith(p['name']+'[')),sep='\n')" > /extras.txt \
    && pip install --no-cache-dir -r /extras.txt
COPY --from=build /dist /dist
COPY --from=bare /bare.txt /bare.txt
RUN pip install --no-index /dist/*.whl && pip check
COPY deity_informant_evidence deity_informant_evidence
COPY tests tests
COPY tools tools
WORKDIR /checks
COPY pyproject.toml .
COPY tests tests
COPY tools tools
CMD ["pytest", "tests/", "-n", "auto", "--dist=worksteal", "--cov=deity_informant_evidence", "--cov-fail-under=86"]
