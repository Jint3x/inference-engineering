# The sub-container the agent works in: Python, git, ripgrep, OpenCode and a normal user without root rights.
# ca-bundle.crt is the cloud container's own certificate file, because its proxy only passes https.
FROM python:3.12-slim
COPY ca-bundle.crt /tmp/ca.crt
RUN sed -i 's|http://deb|https://deb|' /etc/apt/sources.list.d/* && apt-get -o Acquire::https::CAInfo=/tmp/ca.crt update -qq && apt-get -o Acquire::https::CAInfo=/tmp/ca.crt install -y -qq --no-install-recommends git ripgrep procps >/dev/null && rm -rf /var/lib/apt/lists/*
RUN PIP_CERT=/tmp/ca.crt pip install -q --root-user-action=ignore pytest
COPY opencode /usr/local/bin/opencode
RUN chmod 755 /usr/local/bin/opencode && useradd --create-home --shell /bin/bash agent
USER agent
WORKDIR /home/agent/work
