FROM python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
RUN pip install --no-cache-dir pytest==8.4.1
WORKDIR /app
COPY . /tests/
RUN rm -f /tests/Dockerfile
