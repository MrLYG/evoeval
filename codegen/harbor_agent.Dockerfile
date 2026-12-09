# Agent and verifier image. Python 3.9.17, the version of the original's evaluation image.
# The original's evaluation packages (evoeval 0.1.0, evalplus 0.2.0, numpy 1.26.4 and their
# dependencies) are copied unchanged from that image, pinned by digest, into
# /opt/evoeval/site-packages. Only the verifier puts them on its PYTHONPATH (tests/test.sh).
FROM evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c AS evoeval

FROM python:3.9.17-slim-bookworm@sha256:42a5da33675ec5a692e8cdbb09ffa4e39588c10dd9a96235e543c498484ee18e
COPY --from=evoeval /usr/local/lib/python3.9/site-packages /opt/evoeval/site-packages
WORKDIR /workspace
