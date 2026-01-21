# Ultralytics YOLO 🚀, GPL-3.0 license
# License Plate Detection and Recognition System

import re
from pathlib import Path

import pkg_resources as pkg
from setuptools import find_packages, setup

# Settings
FILE = Path(__file__).resolve()
ROOT = FILE.parent  # root directory
README = (ROOT / "README.md").read_text(encoding="utf-8")

# Parse requirements, filtering out comments and empty lines
def parse_requirements(file_path):
    """Parse requirements.txt, ignoring comments and empty lines."""
    requirements = []
    for line in file_path.read_text().splitlines():
        line = line.strip()
        # Skip comments, empty lines, and torch/torchvision (installed separately for CUDA)
        if line and not line.startswith('#'):
            # Skip torch and torchvision as they need special CUDA installation
            if not line.lower().startswith(('torch', '-')):
                requirements.append(line)
    return requirements

REQUIREMENTS = parse_requirements(ROOT / 'requirements.txt')


def get_version():
    file = ROOT / 'ultralytics/__init__.py'
    return re.search(r'^__version__ = [\'"]([^\'"]*)[\'"]', file.read_text(), re.M)[1]


setup(
    name="ultralytics-alpr",  # name of pypi package
    version=get_version(),  # version of pypi package
    python_requires=">=3.8.0",
    license='GPL-3.0',
    description='Ultralytics YOLOv8 License Plate Detection and Recognition with ALPR Stabilization',
    long_description=README,
    long_description_content_type="text/markdown",
    url="https://github.com/ultralytics/ultralytics",
    project_urls={
        'Bug Reports': 'https://github.com/ultralytics/ultralytics/issues',
        'Funding': 'https://ultralytics.com',
        'Source': 'https://github.com/ultralytics/ultralytics',},
    author="Ultralytics",
    author_email='hello@ultralytics.com',
    packages=find_packages(),  # required
    include_package_data=True,
    install_requires=REQUIREMENTS,
    extras_require={
        'dev': [
            'check-manifest',
            'pytest',
            'pytest-cov',
            'coverage',
            'mkdocs',
            'mkdocstrings[python]',
            'mkdocs-material'
        ],
        'gpu': [
            # For CUDA 12.1 (RTX 3050 and newer)
            'torch>=2.0.0',
            'torchvision>=0.15.0',
        ],
    },
    classifiers=[
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Software Development",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows"
    ],
    keywords="machine-learning, deep-learning, vision, ML, DL, AI, YOLO, YOLOv8, ALPR, license-plate, OCR",
    entry_points={
        'console_scripts': [
            'yolo = ultralytics.yolo.cli:cli',
            'ultralytics = ultralytics.yolo.cli:cli'
        ],
    }
)
