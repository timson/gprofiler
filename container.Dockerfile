FROM debian:bookworm-slim AS gprofiler

# Minimal glibc runtime with CA certificates; avoids staticx + PyInstaller onefile
# /tmp extraction (saving ~268 MB disk/page-cache per container and eliminating 2 wrapper processes).
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

ARG ARCH
ARG ONEDIR_PATH=build/${ARCH}/onedir/gprofiler

# lets gProfiler know it is running in a container
ENV GPROFILER_IN_CONTAINER=1
# Cap glibc malloc arenas to reduce multi-threaded heap fragmentation
ENV MALLOC_ARENA_MAX=2

COPY ${ONEDIR_PATH} /opt/gprofiler
RUN chmod +x /opt/gprofiler/gprofiler && ln -s /opt/gprofiler/gprofiler /gprofiler

ENTRYPOINT ["/opt/gprofiler/gprofiler"]
