"""Setup configuration for ModelBench."""

from setuptools import setup, find_packages
from pathlib import Path

long_description = Path("README.md").read_text(encoding="utf-8")

setup(
    name="modelbench",
    version="1.0.0",
    author="Jayant Sharma",
    author_email="jayant.sharma2023@vitstudent.ac.in",
    description="Automated LLM Benchmarking on GPU - Benchmark local models with detailed metrics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jayantzexovo/ModelBench",
    project_urls={
        "Bug Tracker": "https://github.com/jayantzexovo/ModelBench/issues",
        "Documentation": "https://github.com/jayantzexovo/ModelBench#readme",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "pydantic>=2.0.0",
        "pynvml>=11.5.0",
        "jinja2>=3.1.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "gguf": ["llama-cpp-python>=0.2.0"],
        "gptq": ["auto-gptq>=0.7.0"],
        "all": [
            "llama-cpp-python>=0.2.0",
            "auto-gptq>=0.7.0",
            "psutil>=5.9.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "modelbench=modelbench.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Benchmark",
    ],
    keywords="llm benchmark gpu transformers gguf gptq inference performance",
)
