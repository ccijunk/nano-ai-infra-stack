# nano-stack/gateway:t5 — multi-stage static build (C4 §3; form anchor:
# aibrix build/container/Dockerfile L2-31; layer order = root/024).
# Build context = stack root:  docker build -f nano-aibrix/Dockerfile .
#
# Build the gateway binary
FROM golang:1.27-bookworm AS builder

# C4 v1.5: proxy.golang.org is unreachable from the build network; goproxy.cn
# is the declared GOPROXY fallback.
ENV GOPROXY=https://goproxy.cn,direct

ARG TARGETOS
ARG TARGETARCH

WORKDIR /workspace
# Copy the Go Modules manifests (dest must be bare filenames — relative to
# WORKDIR; the src prefix is ours because the build context is the stack root)
COPY nano-aibrix/go.mod go.mod
COPY nano-aibrix/go.sum go.sum
# cache deps before building and copying source so that we don't need to re-download as much
# and so that source changes don't invalidate our downloaded layer
RUN go mod download

# Copy the go source
COPY nano-aibrix/cmd/ cmd/
COPY nano-aibrix/internal/ internal/
# Build
# the GOARCH has not a default value to allow the binary be built according to the host where the command
# was called. For example, if we call make docker-build in a local env which has the Apple Silicon M1 SO
# the docker BUILDPLATFORM arg will be linux/arm64 when for Apple x86 it will be linux/amd64. Therefore,
# by leaving it empty we can ensure that the container and binary shipped on it will have the same platform.
RUN CGO_ENABLED=0 GOOS=${TARGETOS:-linux} GOARCH=${TARGETARCH} go build -a -o gateway cmd/gateway/main.go

# Use distroless as minimal base image to package the gateway binary
# Refer to https://github.com/GoogleContainerTools/distroless for more details
FROM gcr.io/distroless/static:nonroot
WORKDIR /
COPY --from=builder /workspace/gateway .
USER 65532:65532

ENTRYPOINT ["/gateway"]
