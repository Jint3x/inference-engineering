# Build: docker build --network host --secret id=ca,src=CA_BUNDLE --build-arg https_proxy -t agent-box .
FROM python:3.13-slim
RUN --mount=type=secret,id=ca,mode=0444 sed -i 's|http://|https://|' /etc/apt/sources.list.d/debian.sources \
 && apt-get -o Acquire::https::CAInfo=/run/secrets/ca update -qq \
 && apt-get -o Acquire::https::CAInfo=/run/secrets/ca install -y -qq --no-install-recommends git ripgrep curl procps \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 agent && install -d -o agent -g agent /work
USER agent
WORKDIR /work
CMD ["sleep", "infinity"]
