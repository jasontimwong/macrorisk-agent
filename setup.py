from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="macrorisk-agent",
    version="1.0.0",
    author="MacroRisk-Agent Authors",
    author_email="sxubu@connect.ust.hk",
    description="A Retrieval-Augmented Multi-Agent Framework with Deterministic Validation Gates for Auditable Stress Testing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/macrorisk-agent/macrorisk-agent",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
)
