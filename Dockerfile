# memorbit-server, the hosted memory for claude.ai, ChatGPT and other apps.
# docs/hosting.md shows how to run it.

FROM python:3.13-trixie AS build
COPY --from=rust:1-slim-trixie /usr/local/rustup /usr/local/rustup
COPY --from=rust:1-slim-trixie /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY . /src
RUN pip wheel --no-deps --wheel-dir /wheels /src

FROM python:3.13-slim-trixie
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir "$(echo /wheels/memorbit-*.whl)[server]" && rm -r /wheels
RUN useradd --create-home memorbit && install -d -o memorbit -m 700 /data
USER memorbit
EXPOSE 8000
CMD ["memorbit-server", "--host", "0.0.0.0"]
