#!/usr/bin/env python
"""Setup script for SalTTS."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="saltts",
    version="0.1.0",
    author="SalTTS Team",
    description="Real-time, controllable, adaptive neural TTS system for AI VTubers",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/saltts",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "pyworld>=0.3.0",
        "resampy>=0.4.2",
        "stable-baselines3>=2.0.0",
        "hnswlib>=0.7.0",
        "gymnasium>=0.28.0",
        "pyyaml>=6.0",
        "tensorboard>=2.12.0",
        "tqdm>=4.65.0",
        "omegaconf>=2.3.0",
        "hydra-core>=1.3.0",
        "prometheus-client>=0.17.0",
        "psutil>=5.9.0",
        "pandas>=2.0.0",
        "h5py>=3.8.0",
    ],
)
