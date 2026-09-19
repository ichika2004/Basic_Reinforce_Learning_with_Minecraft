FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip openjdk-8-jdk git wget unzip xvfb \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip==23.2.1 setuptools==65.5.0 wheel==0.38.4

RUN pip3 install gym==0.21.0 stable-baselines3==2.1.0 torch torchvision opencv-python

RUN pip3 install minerl==1.0.2 --no-build-isolation

WORKDIR /workspace
