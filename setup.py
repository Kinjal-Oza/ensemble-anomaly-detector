from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ensemble-anomaly-detector",
    version="0.1.0",
    author="Kinjal Vaishnav",
    description="LSTM Autoencoder + Isolation Forest ensemble for network anomaly detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Kinjal-Oza/ensemble-anomaly-detector",
    packages=find_packages(exclude=["tests*", "examples*"]),
    python_requires=">=3.10",
    install_requires=[
        "scikit-learn>=1.4.0",
        "numpy>=1.26.0",
        "joblib>=1.3.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "torch": ["torch>=2.2.0"],
        "prometheus": ["prometheus-client>=0.20.0"],
        "dev": [
            "pytest>=8.0.0",
            "pytest-benchmark>=4.0.0",
            "ruff>=0.4.0",
            "torch>=2.2.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: System Administrators",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Networking :: Monitoring",
    ],
    keywords="anomaly-detection lstm autoencoder isolation-forest network-monitoring prometheus",
)
