# Runtime image for orinfer on NVIDIA Jetson AGX Orin (aarch64 / SM87).
# Build after `cargo build --release --bin orinfer`:
#   docker build -t orinfer:latest .
#
# Run with a mounted prepared model directory:
#   docker run --rm --runtime=nvidia -p 8088:8088 \
#     -v /path/to/qwen4-35b-a3b-vl:/models/qwen4-35b-a3b-vl:ro \
#     orinfer:latest serve /models/qwen4-35b-a3b-vl \
#       --model qwen4-35b-a3b --listen 0.0.0.0:8088 \
#       --cuda-graph decode_only --mtp-drafts auto --prefix-cache-mib 4096

FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /var/lib/orinfer
RUN mkdir -p /var/lib/orinfer/artifacts /models /usr/share/doc/orinfer

COPY target/release/orinfer /usr/local/bin/orinfer
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/doc/orinfer/

EXPOSE 8088

ENTRYPOINT ["orinfer"]
CMD ["serve", "--listen", "0.0.0.0:8088"]
