# Lightweight offline TLC verification image (C5 R1: no host Java/TLC dependency)
FROM eclipse-temurin:21-jre-alpine

RUN apk add --no-cache python3 curl

ARG TLA_VERSION=v1.8.0
ARG TLA_URL=https://github.com/tlaplus/tlaplus/releases/download/${TLA_VERSION}/tla2tools.jar

RUN mkdir -p /opt/tla \
 && curl -fsSL "${TLA_URL}" -o /opt/tla/tla2tools.jar \
 && java -cp /opt/tla/tla2tools.jar tlc2.TLC -h 2>&1 | grep -q "TLC"

WORKDIR /w
