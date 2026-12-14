# Tamarin prover 1.12.0 + Maude 3.5.1, both from their official GitHub
# release binaries, on Ubuntu 24.04. All inputs are pinned:
#   - base image by digest;
#   - both archives by the SHA-256 digests GitHub publishes for the release
#     assets (re-checked below).
# The archives are downloaded on the host by run.sh into .cache/ and copied in,
# because TLS from inside the build container is intercepted on some networks.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG TAMARIN_VERSION=1.12.0
ARG TAMARIN_SHA256=201be06f469e47cff554df6ca93db8366fc2c69d70c61fcbd1370a1074b469c6
ARG MAUDE_VERSION=3.5.1
ARG MAUDE_SHA256=72ed1ca87e3b3d0dfc6ee1436baf154bf04c45ff97d521bec040c5e8dfc8f92c

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libgmp10 libffi8 libncurses6 zlib1g unzip \
 && rm -rf /var/lib/apt/lists/*

COPY .cache/tamarin-prover-${TAMARIN_VERSION}-linux64-ubuntu.tar.gz /tmp/tamarin.tar.gz
COPY .cache/Maude-${MAUDE_VERSION}-linux-x86_64.zip /tmp/maude.zip
RUN echo "${TAMARIN_SHA256}  /tmp/tamarin.tar.gz" | sha256sum -c - \
 && echo "${MAUDE_SHA256}  /tmp/maude.zip" | sha256sum -c - \
 && tar -xzf /tmp/tamarin.tar.gz -C /usr/local/bin tamarin-prover \
 && chmod 0755 /usr/local/bin/tamarin-prover \
 && mkdir -p /opt/maude && unzip -q /tmp/maude.zip -d /opt/maude \
 && chmod 0755 /opt/maude/maude && ln -s /opt/maude/maude /usr/local/bin/maude \
 && rm /tmp/tamarin.tar.gz /tmp/maude.zip

ENV MAUDE_LIB=/opt/maude \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8
WORKDIR /work
ENTRYPOINT ["tamarin-prover"]
