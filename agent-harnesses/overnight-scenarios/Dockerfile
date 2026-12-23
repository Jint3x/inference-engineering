# The sealed container for the agent and for the stand-in office services: Python, git, OpenCode with its packages, a normal user.
# ca-bundle.crt is the cloud container's own certificate file. It is only used while building.
FROM python:3.12-slim
COPY ca-bundle.crt /tmp/ca.crt
RUN sed -i 's|http://deb|https://deb|' /etc/apt/sources.list.d/* && apt-get -o Acquire::https::CAInfo=/tmp/ca.crt update -qq \
 && apt-get -o Acquire::https::CAInfo=/tmp/ca.crt install -y -qq --no-install-recommends git ripgrep procps sqlite3 file >/dev/null && rm -rf /var/lib/apt/lists/*
RUN PIP_CERT=/tmp/ca.crt pip install -q --root-user-action=ignore pytest openpyxl
COPY opencode /usr/local/bin/opencode
RUN chmod 755 /usr/local/bin/opencode && useradd --create-home --shell /bin/bash agent
# OpenCode installs this package by itself in every new home folder, which needs the internet and more than a minute.
COPY --chown=agent:agent opencode-packages /home/agent/.config/opencode
RUN rm /tmp/ca.crt && mkdir -p /home/agent/work && chown agent:agent /home/agent/work
USER agent
WORKDIR /home/agent/work
